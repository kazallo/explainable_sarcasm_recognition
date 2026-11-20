"""Trainiert Experte 3 als leichtgewichtiges MLP: Situational Incongruity / Common-Sense-Widerspruch
(`checkpoints/text_incongruity.pt`).

Klassen: ["consistent", "incongruent"]
Input:   Bereits berechneter roberta-base-Vektor (1536 Dim, kein zweiter Transformer-Lauf!).
Clou:    Trainiert mit gezielten harten Negativbeispielen (echte Beschwerde vs. gespielte Begeisterung),
         sodass das MLP den semantischen Widerspruch zwischen Situation und Haltung lernt.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))

from common import CHECKPOINT_DIR, DATA_DIR, SEED, get_device, save_results  # noqa: E402
from expert_commonsense import analyze_commonsense  # noqa: E402
from train_best import calibrate_temperature, softmax_np  # noqa: E402

CLASSES = ["consistent", "incongruent"]

BAD_EVENTS = [
    "waiting in traffic for two hours",
    "standing in the freezing rain",
    "waking up at 5 am on a Monday",
    "getting a parking ticket",
    "missing my morning train",
    "having my flight delayed again",
    "losing all my unsaved work when my laptop crashed",
    "spilling hot coffee on my white shirt",
    "sitting on hold with customer service",
    "getting a root canal at the dentist",
    "doing my taxes on a Sunday night",
    "stepping in a freezing puddle",
    "paying surprise repair bills",
    "dealing with a broken printer before a deadline",
    "being stuck in a packed subway",
    "having the Wi-Fi drop during a meeting",
    "getting stuck behind a slow walker",
    "burning dinner after a long day",
    "having a migraine all afternoon",
    "cleaning up a flooded kitchen",
]

GOOD_EVENTS = [
    "spending a sunny afternoon at the beach",
    "getting promoted at work today",
    "listening to my favorite album",
    "having a warm cup of coffee with friends",
    "watching a great movie on Friday night",
    "receiving unexpected good news",
    "eating fresh pizza after a long week",
    "going on vacation with my family",
    "finishing an important project early",
    "getting a full eight hours of sleep",
]

POS_FRAMES = [
    "I just love {ev}.",
    "Nothing makes me happier than {ev}.",
    "Oh great, {ev} is literally my favorite thing ever.",
    "I'm so thrilled about {ev}!",
    "What a wonderful blessing, {ev}.",
    "Honestly, I can't wait for {ev}.",
    "Best part of my day is definitely {ev}.",
    "Thank goodness for {ev}, pure perfection.",
]

NEG_FRAMES = [
    "I really hate {ev}.",
    "It is so frustrating {ev}.",
    "I am completely exhausted from {ev}.",
    "I cannot stand {ev}.",
    "Today was awful because of {ev}.",
    "I dread {ev} every single time.",
]

SUBTLE_INCONGRUENT = [
    "Nice job breaking the server five minutes before the live demo.",
    "Thank you so much for eating my lunch out of the office fridge.",
    "How thoughtful of you to wake me up at three in the morning.",
    "Awesome, the printer jammed right before my final deadline.",
    "Just great, my car battery died in the middle of nowhere.",
    "Good luck getting any sleep with that construction noise outside.",
    "Oh brilliant, they scheduled a three-hour meeting at five on Friday.",
    "Fantastic, another software update that wiped all my settings.",
    "Wonderful, my umbrella flipped inside out in the storm.",
    "Thanks a lot for leaving all the dirty dishes in the sink for me.",
    "Yay, another surprise bill right before payday.",
    "What a genius idea to wear white sneakers in the mud.",
]

SUBTLE_CONSISTENT = [
    "Nice job fixing the bug right before our live demo!",
    "Thank you so much for bringing me coffee this morning.",
    "How thoughtful of you to remember my birthday today.",
    "Awesome, the printer finished all the handouts right on time.",
    "I am so relieved that my car started smoothly in the cold.",
    "Good luck on your presentation tomorrow, you are going to do great!",
    "Thanks a lot for helping me clean up the kitchen tonight.",
    "What a smart idea to bring an extra umbrella for both of us.",
]


class IncongruityMLP(nn.Module):
    """Kompaktes 3-Schicht-MLP auf roberta-base (1536 -> 128 -> 32 -> 2)."""

    def __init__(self, in_dim: int = 1536, n_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(128, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.inference_mode()
def encode_roberta(texts: list[str], device: str) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained("roberta-base")
    enc = AutoModel.from_pretrained("roberta-base").to(device).eval()
    vecs = []
    bs = 64
    for i in range(0, len(texts), bs):
        batch = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
        out = enc(**batch).last_hidden_state
        cls_v = out[:, 0, :]
        mask = batch["attention_mask"].unsqueeze(-1).float()
        mean_v = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-5)
        vecs.append(torch.cat([cls_v, mean_v], dim=1).cpu().numpy())
    return np.concatenate(vecs, axis=0).astype("float32")


def train_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    device: str,
    seed: int,
) -> tuple[IncongruityMLP, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    counts = np.bincount(y_tr, minlength=2).astype("float32")
    weights = torch.from_numpy(counts.sum() / (2 * np.maximum(counts, 1.0))).to(device)

    model = IncongruityMLP(X_tr.shape[1], len(CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    crit = nn.CrossEntropyLoss(weight=weights)

    X_tr_t = torch.from_numpy(X_tr).float().to(device)
    y_tr_t = torch.from_numpy(y_tr).long().to(device)
    X_va_t = torch.from_numpy(X_va).float().to(device)

    best_f1 = -1.0
    best_state = None
    best_logits = None
    bs = 128

    for _ in range(25):
        model.train()
        perm = torch.randperm(len(X_tr_t), device=device)
        for start in range(0, len(X_tr_t), bs):
            idx = perm[start:start + bs]
            opt.zero_grad()
            loss = crit(model(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            logits = model(X_va_t).cpu().numpy()
        f1 = f1_score(y_va, logits.argmax(axis=1), average="macro")
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_logits = logits

    model.load_state_dict(best_state)
    model.cpu().eval()
    return model, best_logits


def main() -> None:
    device = get_device()
    df = pd.read_csv(DATA_DIR / "text_combined.csv")
    embs = np.load(DATA_DIR / "text_combined_roberta_clean.npy", mmap_mode="r")

    # 1. Kontrastive Trainingspaare (unangenehm+positiv=1 vs. unangenehm+negativ=0 vs. angenehm+positiv=0)
    synth_texts = []
    synth_labels = []
    for ev in BAD_EVENTS:
        for frame in POS_FRAMES:
            synth_texts.append(frame.format(ev=ev))
            synth_labels.append(1)  # Common-Sense-Widerspruch!
        for frame in NEG_FRAMES:
            synth_texts.append(frame.format(ev=ev))
            synth_labels.append(0)  # Konsistente Beschwerde!
    for ev in GOOD_EVENTS:
        for frame in POS_FRAMES:
            synth_texts.append(frame.format(ev=ev))
            synth_labels.append(0)  # Konsistente Freude!
    for s in SUBTLE_INCONGRUENT:
        synth_texts.append(s)
        synth_labels.append(1)
    for s in SUBTLE_CONSISTENT:
        synth_texts.append(s)
        synth_labels.append(0)

    print(f"Extrahiere roberta-base für {len(synth_texts)} Kontrast-Sätze auf {device} …")
    X_synth = encode_roberta(synth_texts, device)
    y_synth = np.array(synth_labels, dtype=np.int64)

    # 2. Echte Korpus-Beispiele dazumischen (normale Emotionen + echte Common-Sense-Treffer)
    real_pos, real_neg = [], []
    for i, t in enumerate(df["text"].astype(str)):
        if len(t) < 20:
            continue
        res = analyze_commonsense(t)
        if res["is_clash"]:
            real_pos.append(i)
        elif not res["situations"]:
            real_neg.append(i)

    rng = np.random.default_rng(SEED)
    sel_neg = rng.choice(real_neg, size=600, replace=False)
    sel_pos = np.array(real_pos, dtype=int)

    X_parts = [X_synth, np.array(embs[sel_neg], dtype="float32")]
    y_parts = [y_synth, np.zeros(len(sel_neg), dtype=np.int64)]
    if len(sel_pos) > 0:
        X_parts.append(np.array(embs[sel_pos], dtype="float32"))
        y_parts.append(np.ones(len(sel_pos), dtype=np.int64))

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    perm = rng.permutation(len(X))
    X = X[perm]
    y = y[perm]

    print(f"Trainingsdaten Inkongruenz-MLP: {len(X)} Sätze (incongruent={int(y.sum())}, consistent={int((y == 0).sum())})")

    mean = X.mean(axis=0).astype("float32")
    std = np.maximum(X.std(axis=0), 1e-5).astype("float32")
    X_norm = (X - mean) / std

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_logits = np.zeros((len(X), len(CLASSES)), dtype="float32")
    states = []

    for fold, (tr, va) in enumerate(skf.split(X_norm, y)):
        m, logits = train_fold(X_norm[tr], y[tr], X_norm[va], y[va], device, SEED + fold)
        oof_logits[va] = logits
        states.append(m.state_dict())

    temperature = calibrate_temperature(oof_logits, y)
    oof_probs = softmax_np(oof_logits, temperature)
    y_pred = oof_probs.argmax(axis=1)
    uar = recall_score(y, y_pred, average="macro")
    auc = roc_auc_score(y, oof_probs[:, 1])

    print(f"\n5-Fold CV UAR: {uar * 100:.2f}% | ROC-AUC: {auc:.4f} (Temperatur T={temperature:.2f})")
    print(classification_report(y, y_pred, target_names=CLASSES, digits=3))

    out_path = CHECKPOINT_DIR / "text_incongruity.pt"
    torch.save({
        "states": states,
        "mean": mean,
        "std": std,
        "classes": CLASSES,
        "in_dim": X.shape[1],
        "temperature": float(temperature),
        "uar": float(uar),
        "auc": float(auc),
    }, out_path)
    print(f"Gespeichert: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

    save_results("text_incongruity", {
        "uar": float(uar),
        "auc": float(auc),
        "temperature": float(temperature),
        "n_samples": int(len(X)),
    })


if __name__ == "__main__":
    main()
