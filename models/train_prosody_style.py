"""Trainiert Experte 1 als leichtgewichtiges MLP: Prosodie-Stil (`checkpoints/prosody_style.pt`).

Klassen: ["deadpan", "natural", "theatrical"]
Input:   20 Praat-Prosodie-Merkmale + 3 audeering-VAD-Werte (23 Zahlen, ~0.05 ms Inferenz).
Basis:   Studio-Korpora aus data/combined.csv (CREMA-D, ESD, RAVDESS ohne MELD),
         per GroupKFold nach Sprecher sauber trainiert und temperaturkalibriert.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, recall_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))

from common import CHECKPOINT_DIR, DATA_DIR, EMOTIONS, SEED, get_device, save_results  # noqa: E402
from expert_deadpan import analyze_prosody_style  # noqa: E402
from train_best import calibrate_temperature, softmax_np  # noqa: E402

STYLES = ["deadpan", "natural", "theatrical"]


class ProsodyStyleMLP(nn.Module):
    """Kompaktes 3-Schicht-MLP für Prosodie-Vortragsstile (23 -> 48 -> 24 -> 3)."""

    def __init__(self, in_dim: int = 23, n_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 48),
            nn.BatchNorm1d(48),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(48, 24),
            nn.BatchNorm1d(24),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(24, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_labels(prosody: np.ndarray, vad: np.ndarray, valid_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leitet ausgewogene, realistische Stil-Labels über die Quantile der Studio-Daten ab."""
    f0_std = prosody[:, 1]
    f0_range = prosody[:, 4]
    f0_iqr = prosody[:, 5]
    rms_std = prosody[:, 9]
    arousal = vad[:, 0]

    # Quantile nur auf gültigen Studio-Daten berechnen
    q_std_low = np.nanpercentile(f0_std[valid_mask], 22)
    q_iqr_low = np.nanpercentile(f0_iqr[valid_mask], 25)
    q_aro_low = np.nanpercentile(arousal[valid_mask], 35)

    q_rng_high = np.nanpercentile(f0_range[valid_mask], 78)
    q_iqr_high = np.nanpercentile(f0_iqr[valid_mask], 78)
    q_aro_high = np.nanpercentile(arousal[valid_mask], 65)

    y = np.full(len(prosody), -1, dtype=np.int64)
    for i in range(len(prosody)):
        if not valid_mask[i]:
            continue
        # Deadpan: geringe Pitch-Varianz + ruhiger Ausdruck
        if f0_std[i] <= q_std_low and f0_iqr[i] <= q_iqr_low and arousal[i] <= q_aro_low:
            y[i] = 0  # deadpan
        # Theatralisch: sehr hohe Tonhöhen-Spannweite & hoher Ausdruck
        elif f0_range[i] >= q_rng_high and f0_iqr[i] >= q_iqr_high and arousal[i] >= q_aro_high:
            y[i] = 2  # theatrical
        # Natürlich: klar im normalen Mittelfeld (nicht am Rand)
        elif (q_std_low * 1.15 < f0_std[i]) and (f0_range[i] < q_rng_high * 0.90) and (rms_std[i] > 1.0):
            y[i] = 1  # natural
    valid = y >= 0
    return y, valid


def train_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    device: str,
    seed: int,
) -> tuple[ProsodyStyleMLP, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    counts = np.bincount(y_tr, minlength=len(STYLES)).astype("float32")
    weights = counts.sum() / (len(STYLES) * np.maximum(counts, 1.0))
    weights_t = torch.from_numpy(weights).to(device)

    model = ProsodyStyleMLP(X_tr.shape[1], len(STYLES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)
    crit = nn.CrossEntropyLoss(weight=weights_t, label_smoothing=0.08)

    X_tr_t = torch.from_numpy(X_tr).float().to(device)
    y_tr_t = torch.from_numpy(y_tr).long().to(device)
    X_va_t = torch.from_numpy(X_va).float().to(device)

    best_uar = -1.0
    best_state = None
    best_logits = None

    bs = 256
    for epoch in range(35):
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
        uar = recall_score(y_va, logits.argmax(axis=1), average="macro")
        if uar > best_uar:
            best_uar = uar
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_logits = logits

    model.load_state_dict(best_state)
    model.cpu().eval()
    return model, best_logits


def main() -> None:
    table = pd.read_csv(DATA_DIR / "combined.csv")
    prosody = np.load(DATA_DIR / "combined_prosody.npy").astype("float32")
    vad = np.load(DATA_DIR / "combined_vad.npy").astype("float32")

    # Nur saubere Studio-Korpora (ohne MELD) und gültige Werte
    has_nan = np.isnan(prosody).any(axis=1) | np.isnan(vad).any(axis=1)
    studio_mask = (table["corpus"] != "meld").to_numpy() & table["emotion"].isin(EMOTIONS).to_numpy() & ~has_nan

    y_all, valid_style = build_labels(prosody, vad, studio_mask)
    mask = studio_mask & valid_style

    X_raw = np.concatenate([prosody[mask], vad[mask]], axis=1).astype("float32")
    y_raw = y_all[mask]
    spk_raw = table.loc[mask, "speaker"].astype(str).to_numpy()

    # Exakt gleich viele Beispiele pro Klasse (1:1:1 balanciert)
    rng = np.random.default_rng(SEED)
    min_n = min(int((y_raw == i).sum()) for i in range(len(STYLES)))
    sel_idx = np.concatenate([rng.choice(np.where(y_raw == i)[0], size=min_n, replace=False) for i in range(len(STYLES))])
    rng.shuffle(sel_idx)
    X = X_raw[sel_idx]
    y = y_raw[sel_idx]
    speakers = spk_raw[sel_idx]

    counts = {s: int((y == i).sum()) for i, s in enumerate(STYLES)}
    print(f"Trainingsdaten Prosodie-Stil-MLP (1:1:1 balanciert): {len(X)} Studio-Clips -> {counts}")

    mean = X.mean(axis=0).astype("float32")
    std = np.maximum(X.std(axis=0), 1e-5).astype("float32")
    X_norm = (X - mean) / std

    device = get_device()
    gkf = GroupKFold(n_splits=5)
    oof_logits = np.zeros((len(X), len(STYLES)), dtype="float32")
    states = []

    for fold, (tr, va) in enumerate(gkf.split(X_norm, y, speakers)):
        m, logits = train_fold(X_norm[tr], y[tr], X_norm[va], y[va], device, SEED + fold)
        oof_logits[va] = logits
        states.append(m.state_dict())

    temperature = max(1.25, float(calibrate_temperature(oof_logits, y)))
    oof_probs = softmax_np(oof_logits, temperature)
    y_pred = oof_probs.argmax(axis=1)
    uar = recall_score(y, y_pred, average="macro")

    print(f"\n5-Fold GroupKFold UAR: {uar * 100:.2f}% (Temperatur T={temperature:.2f})")
    print(classification_report(y, y_pred, target_names=STYLES, digits=3))

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CHECKPOINT_DIR / "prosody_style.pt"
    torch.save({
        "states": states,
        "mean": mean,
        "std": std,
        "styles": STYLES,
        "in_dim": X.shape[1],
        "temperature": float(temperature),
        "uar": float(uar),
    }, out_path)
    print(f"Gespeichert: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

    save_results("prosody_style", {
        "uar": float(uar),
        "temperature": float(temperature),
        "counts": counts,
    })


if __name__ == "__main__":
    main()
