"""Trainiert Experte 2 als leichtgewichtiges MLP: Hyperbel-Detektor (`checkpoints/text_hyperbole.pt`).

Klassen: ["normal", "hyperbolic"]
Input:   Bereits berechneter roberta-base-Vektor (1536 Dim, kein zweiter Transformer-Lauf!).
Laufzeit: ~0.2 ms Inferenzzeit auf CPU/MPS.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))

from common import CHECKPOINT_DIR, DATA_DIR, SEED, get_device, save_results  # noqa: E402
from expert_hyperbole import analyze_hyperbole  # noqa: E402
from train_best import calibrate_temperature, softmax_np  # noqa: E402

CLASSES = ["normal", "hyperbolic"]


class HyperboleMLP(nn.Module):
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


def train_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    device: str,
    seed: int,
) -> tuple[HyperboleMLP, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = HyperboleMLP(X_tr.shape[1], len(CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    crit = nn.CrossEntropyLoss()

    X_tr_t = torch.from_numpy(X_tr).float().to(device)
    y_tr_t = torch.from_numpy(y_tr).long().to(device)
    X_va_t = torch.from_numpy(X_va).float().to(device)

    best_f1 = -1.0
    best_state = None
    best_logits = None
    bs = 256

    for _ in range(20):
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
    df = pd.read_csv(DATA_DIR / "text_combined.csv")
    embs = np.load(DATA_DIR / "text_combined_roberta_clean.npy", mmap_mode="r")
    assert len(df) == len(embs)

    pos_idx = []
    neg_idx = []
    texts = df["text"].astype(str).tolist()
    for i, t in enumerate(texts):
        if len(t) < 15:
            continue
        res = analyze_hyperbole(t)
        if res["hyperbole_score"] >= 0.45:
            pos_idx.append(i)
        elif res["hyperbole_score"] == 0.0:
            neg_idx.append(i)

    rng = np.random.default_rng(SEED)
    max_n = min(len(pos_idx), 10000)
    pos_sel = rng.choice(pos_idx, size=max_n, replace=False)
    neg_sel = rng.choice(neg_idx, size=max_n, replace=False)

    sel = np.concatenate([pos_sel, neg_sel])
    y = np.concatenate([np.ones(max_n, dtype=np.int64), np.zeros(max_n, dtype=np.int64)])
    perm = rng.permutation(len(sel))
    sel = sel[perm]
    y = y[perm]

    print(f"Trainingsdaten Hyperbel-MLP: {len(sel)} Sätze ({max_n} hyperbolic, {max_n} normal)")
    X = np.array(embs[sel], dtype="float32")

    mean = X.mean(axis=0).astype("float32")
    std = np.maximum(X.std(axis=0), 1e-5).astype("float32")
    X_norm = (X - mean) / std

    device = get_device()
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

    out_path = CHECKPOINT_DIR / "text_hyperbole.pt"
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

    save_results("text_hyperbole", {
        "uar": float(uar),
        "auc": float(auc),
        "temperature": float(temperature),
        "n_samples": int(len(sel)),
    })


if __name__ == "__main__":
    main()
