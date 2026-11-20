"""Trainiert das Text-Kontrarietäts-Modell (Widersprüche / Stimmungs-Brüche innerhalb eines Satzes).

Architektur (`TextContrastNet`):
  Zwei-Zweig-Netz, damit die 26 expliziten Stimmungs-Sprung-Merkmale (Valenz Satzteil 1 vs. Satzteil 2,
  Vorzeichenwechsel `val_1 * val_2`, `max_clash`) nicht in den 3072 RoBERTa-Zahlen untergehen:
    - Zweig 1 (Semantik, 3072 -> 256 -> 128): Gesamtsatz-Embedding + `|Teil 1 - Teil 2|`
    - Zweig 2 (Stimmungs-Bruch, 26 -> 64 -> 64): Explizite Stimmungs- und Valenz-Differenzen aus `text_emotion.pt`
    - Fusions-Kopf (192 -> 64 -> 2): klassifiziert `consistent` (0) vs. `contrast` (1)

Ergebnis: checkpoints/text_contrast.pt und results/text_contrast.json

Aufruf: uv run models/train_text_contrast.py --seeds 5
"""

import argparse

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from torch import nn

from common import CHECKPOINT_DIR, DATA_DIR, per_corpus_uar, save_results

CLASSES = ["consistent", "contrast"]
N_EMB = 3072
N_MOOD = 26
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
BATCH_SIZE = 128
MAX_EPOCHS = 60
PATIENCE = 12


class TextContrastNet(nn.Module):
    """Zwei-Zweig-Netz: Semantischer Satzteil-Unterschied (3072) + expliziter Stimmungs-Sprung (26)."""

    def __init__(self, n_emb: int = N_EMB, n_mood: int = N_MOOD) -> None:
        super().__init__()
        self.n_emb = n_emb
        self.sem_branch = nn.Sequential(
            nn.LayerNorm(n_emb),
            nn.Dropout(0.30),
            nn.Linear(n_emb, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(0.45),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Dropout(0.35),
        )
        self.mood_branch = nn.Sequential(
            nn.LayerNorm(n_mood),
            nn.Linear(n_mood, 64),
            nn.GELU(),
            nn.LayerNorm(64),
            nn.Dropout(0.20),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.LayerNorm(64),
        )
        self.head = nn.Sequential(
            nn.Linear(128 + 64, 64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_sem = x[:, : self.n_emb]
        x_mood = x[:, self.n_emb :]
        h = torch.cat([self.sem_branch(x_sem), self.mood_branch(x_mood)], dim=1)
        return self.head(h)


@torch.no_grad()
def predict_logits(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    model.eval()
    out = []
    for start in range(0, len(x), 1024):
        out.append(model(x[start : start + 1024]).cpu().numpy())
    return np.concatenate(out)


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    scaled = logits / max(temp, 1e-3)
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def calibrate_temperature(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    def nll(t: float) -> float:
        probs = np.clip(softmax_np(logits_val, t), 1e-7, 1.0)
        return float(-np.mean(np.log(probs[np.arange(len(y_val)), y_val])))

    res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
    return float(res.x)


def sample_weights(table, train_mask: np.ndarray) -> torch.Tensor:
    group = (table["corpus"] + "_" + table["emotion"]).to_numpy()[train_mask]
    _, inverse, counts = np.unique(group, return_inverse=True, return_counts=True)
    w = (1.0 / counts)[inverse]
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def main(seeds: int) -> None:
    import pandas as pd

    table = pd.read_csv(DATA_DIR / "text_contrast.csv")
    features = np.load(DATA_DIR / "text_contrast_features.npy").astype("float32")
    assert len(table) == len(features)

    masks = {s: (table["split"] == s).to_numpy() for s in ("train", "val", "test")}
    mean = features[masks["train"]].mean(axis=0)
    std = features[masks["train"]].std(axis=0) + 1e-6
    normed = torch.from_numpy((features - mean) / std)
    labels = torch.tensor(table["label"].to_numpy(), dtype=torch.long)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Text-Kontrarietäts-Modell (3 Korpora: semeval, figlang, spoken_clash), Gerät: {device}")
    print(f"Sätze: { masks['train'].sum() } Training, { masks['val'].sum() } Validierung, { masks['test'].sum() } Test\n", flush=True)

    x = {s: normed[masks[s]].to(device) for s in masks}
    y = {s: labels[masks[s]] for s in masks}
    y_train_dev = y["train"].to(device)
    weights_dev = sample_weights(table, masks["train"]).to(device)

    states = []
    val_logits_list, test_logits_list = [], []
    seed_test_uars, seed_corpus_means = [], []

    for seed in range(seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = TextContrastNet(N_EMB, features.shape[1] - N_EMB).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        steps = MAX_EPOCHS * (len(x["train"]) // BATCH_SIZE + 1)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LEARNING_RATE, total_steps=steps)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05, reduction="none")

        best, best_state, bad = -1.0, None, 0
        for epoch in range(MAX_EPOCHS):
            model.train()
            order = torch.randperm(len(x["train"]), device=device)
            for start in range(0, len(order), BATCH_SIZE):
                b = order[start : start + BATCH_SIZE]
                xb = x["train"][b] + 0.05 * torch.randn_like(x["train"][b])
                logits = model(xb)
                loss = (loss_fn(logits, y_train_dev[b]) * weights_dev[b]).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                schedule.step()

            v_log = predict_logits(model, x["val"])
            v_pred = v_log.argmax(axis=1)
            by_c = per_corpus_uar(table, masks["val"], y["val"].numpy(), v_pred)
            score = float(np.mean(list(by_c.values())))
            if score > best:
                best, bad = score, 0
                best_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad == PATIENCE:
                    break

        model.load_state_dict(best_state)
        states.append(best_state)
        v_log = predict_logits(model, x["val"])
        t_log = predict_logits(model, x["test"])
        val_logits_list.append(v_log)
        test_logits_list.append(t_log)

        t_pred_s = t_log.argmax(axis=1)
        seed_test_uars.append(float(recall_score(y["test"].numpy(), t_pred_s, average="macro")))
        seed_corpus_means.append(float(np.mean(list(per_corpus_uar(table, masks["test"], y["test"].numpy(), t_pred_s).values()))))
        print(f"  Seed {seed}: Validierung (Mittel der Korpus-UARs) {best:.1%}, {epoch + 1} Epochen", flush=True)

    mean_val_logits = np.mean(val_logits_list, axis=0)
    mean_test_logits = np.mean(test_logits_list, axis=0)
    temperature = calibrate_temperature(mean_val_logits, y["val"].numpy())
    proba_test = softmax_np(mean_test_logits, temperature)
    pred = proba_test.argmax(axis=1)
    y_test_np = y["test"].numpy()

    test_uar = float(recall_score(y_test_np, pred, average="macro"))
    test_f1 = float(f1_score(y_test_np, pred, average="macro"))
    by_corpus = per_corpus_uar(table, masks["test"], y_test_np, pred)
    recalls = recall_score(y_test_np, pred, average=None)

    print(f"\nEinzel-Seeds (n={seeds}):")
    print(f"  Test-UAR gesamt:      {np.mean(seed_test_uars):.1%} ± {np.std(seed_test_uars):.1%}")
    print(f"  Mittel der Korpora:   {np.mean(seed_corpus_means):.1%} ± {np.std(seed_corpus_means):.1%}")
    print(f"\nKalibriertes Ensemble (Temperatur T={temperature:.2f}):")
    print(f"Test: UAR gesamt {test_uar:.1%}, Macro-F1 {test_f1:.1%}, Mittel der Korpora {np.mean(list(by_corpus.values())):.1%}")
    print("  pro Korpus: " + ", ".join(f"{c} {v:.1%}" for c, v in by_corpus.items()))
    for c_name, r in zip(CLASSES, recalls):
        print(f"  {c_name:<12} {r:.1%}")
    print("\nVerwechslungsmatrix (Zeile = richtig, Spalte = vorhergesagt):")
    print(f"{'':<12}" + "".join(f"{c:>12}" for c in CLASSES))
    for c_name, row in zip(CLASSES, confusion_matrix(y_test_np, pred)):
        print(f"{c_name:<12}" + "".join(f"{n:>12}" for n in row))

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    torch.save({
        "states": states,
        "mean": mean,
        "std": std,
        "classes": CLASSES,
        "temperature": temperature,
        "n_emb": N_EMB,
        "n_mood": int(features.shape[1] - N_EMB),
    }, CHECKPOINT_DIR / "text_contrast.pt")

    save_results("text_contrast", {
        "dataset": "text_contrast",
        "seeds": seeds,
        "temperature": temperature,
        "seed_test_uar_mean": float(np.mean(seed_test_uars)),
        "seed_test_uar_std": float(np.std(seed_test_uars)),
        "seed_corpus_uar_mean": float(np.mean(seed_corpus_means)),
        "seed_corpus_uar_std": float(np.std(seed_corpus_means)),
        "test_uar": test_uar,
        "test_macro_f1": test_f1,
        "test_uar_per_corpus": by_corpus,
        "recall": dict(zip(CLASSES, map(float, recalls))),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    main(parser.parse_args().seeds)
