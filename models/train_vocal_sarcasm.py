"""Säule 2: Vokaler Sarkasmus-Indikator (rein auf Audio/Prosodie/Stimmverlauf, 0 Text-Features).

Nutzt exakt dieselbe strenge Episoden-Trennung wie train_multidomain_sarcasm.py:
  - PodSarc Test: 3 komplette Episoden (78, 79, 80; n=1.026, natürliche Verteilung)
  - MUStARD++ Test: 20 % komplette TV-Episoden-/Szenen-Blöcke (GroupShuffleSplit)

Erzeugt:
  - checkpoints/vocal_sarcasm.pt (5-Fold-Ensemble für die Live-Demo)
  - data/vocal_sarcasm_oof_and_test.npz (leak-freie OOF- & Blind-Test-Scores für die 3-Säulen-Fusion)
  - results/vocal_sarcasm.json (Audio-Only Ablations-Baseline)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "features"))

from common import CHECKPOINT_DIR, DATA_DIR, SEED, get_device, save_results  # noqa: E402
from train_best import calibrate_temperature, softmax_np  # noqa: E402
from train_multidomain_sarcasm import PODSARC_TEST_EPISODES, eval_split, mustard_episode_group  # noqa: E402
from train_sarcasm_meta import CLASSES  # noqa: E402

# Reine Audio-/Prosodie-Spalten aus der 2.081-Dim-Matrix (20 explizite Audio-Werte + 1.024 audEERING = 1.044 Dim)
VOCAL_EXPLICIT_COLS = [
    0, 1, 2, 3,          # Stimm-Emotion (anger, joy, neutral, sadness)
    4, 5, 6,             # Stimm-VAD (arousal, dominance, valence)
    14, 15, 16,          # Prosodie-Stil (deadpan, natural, theatrical)
    20, 21, 22, 23,      # Stimmqualität & Tempo (rate, hnr, jitter, shimmer)
    27, 28, 29, 30, 31, 32,  # Stimmverlauf (1. vs. 2. Satzhälfte + Steigung)
]
VOCAL_EMB_SLICE = slice(33, 1057)  # 1024-dim audEERING


def extract_vocal_matrix(X_full: np.ndarray) -> np.ndarray:
    return np.concatenate([X_full[:, VOCAL_EXPLICIT_COLS], X_full[:, VOCAL_EMB_SLICE]], axis=1).astype("float32")


class VocalSarcasmMLP(nn.Module):
    """Dual-Branch Audio-Only Sarkasmus-Indikator (20 Prosodie/Stimm-Werte + 1024 audEERING)."""

    def __init__(self, in_dim: int = 1044, n_classes: int = 2) -> None:
        super().__init__()
        self.pros_dim = in_dim - 1024
        self.pros_branch = nn.Sequential(
            nn.Linear(self.pros_dim, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.emb_branch = nn.Sequential(
            nn.Dropout(0.55),
            nn.Linear(1024, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.net = nn.Sequential(
            nn.Linear(56, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = self.pros_branch(x[:, : self.pros_dim])
        xe = self.emb_branch(x[:, self.pros_dim :])
        return self.net(torch.cat([xp, xe], dim=1))


def main() -> None:
    pod = np.load(DATA_DIR / "podsarc_fusion_nocontext_11024.npz")
    mus = np.load(DATA_DIR / "mustard_pp_fusion_nocontext.npz")
    Xp = extract_vocal_matrix(pod["X"])
    yp = pod["y"].astype("int64")
    Xm = extract_vocal_matrix(mus["X"])
    ym = mus["y"].astype("int64")

    with open(DATA_DIR / "podsarc_annotations.json") as f:
        pod_raw = [r for r in json.load(f) if str(r.get("text", "")).strip()]
    pod_eps = np.array([str(r["nid"]).split("_")[0] for r in pod_raw])
    pod_te_mask = np.isin(pod_eps, list(PODSARC_TEST_EPISODES))
    pod_tr_mask = ~pod_te_mask

    Xp_tr, yp_tr, ep_p_tr = Xp[pod_tr_mask], yp[pod_tr_mask], pod_eps[pod_tr_mask]
    Xp_te, yp_te = Xp[pod_te_mask], yp[pod_te_mask]

    with open(DATA_DIR / "mustard_pp_sarcasm.json") as f:
        mus_meta = json.load(f)
    mus_groups = np.array([
        mustard_episode_group(k, v.get("show", ""))
        for k, v in mus_meta.items()
        if (DATA_DIR / "mustard_pp_audio" / f"{k}.wav").exists()
    ])
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    m_tr_idx, m_te_idx = next(gss.split(Xm, ym, groups=mus_groups))
    Xm_tr, ym_tr, grp_m_tr = Xm[m_tr_idx], ym[m_tr_idx], mus_groups[m_tr_idx]
    Xm_te, ym_te = Xm[m_te_idx], ym[m_te_idx]

    X_pool_w = np.concatenate([Xp_tr, np.repeat(Xm_tr, 4, axis=0)], axis=0)
    mean = X_pool_w.mean(axis=0).astype("float32")
    std = np.maximum(X_pool_w.std(axis=0), 1e-5).astype("float32")

    Xp_tr_n = (Xp_tr - mean) / std
    Xm_tr_n = (Xm_tr - mean) / std

    device = get_device()
    print(f"Starte Säule 2 (Vokaler Sarkasmus-Indikator, in_dim={Xp.shape[1]}, 0 Text-Features) auf {device} …", flush=True)

    gkf_p = GroupKFold(n_splits=5)
    gkf_m = GroupKFold(n_splits=5)
    oof_p = np.zeros((len(Xp_tr), 2), dtype="float32")
    oof_m = np.zeros((len(Xm_tr), 2), dtype="float32")
    states = []
    t0 = time.perf_counter()

    for fold, ((tr_p, va_p), (tr_m, va_m)) in enumerate(
        zip(gkf_p.split(Xp_tr_n, yp_tr, groups=ep_p_tr), gkf_m.split(Xm_tr_n, ym_tr, groups=grp_m_tr))
    ):
        torch.manual_seed(SEED + fold)
        np.random.seed(SEED + fold)

        X_f_tr = np.concatenate([Xp_tr_n[tr_p], np.repeat(Xm_tr_n[tr_m], 4, axis=0)], axis=0)
        y_f_tr = np.concatenate([yp_tr[tr_p], np.repeat(ym_tr[tr_m], 4, axis=0)], axis=0)
        dl_tr = DataLoader(
            TensorDataset(torch.from_numpy(X_f_tr).float(), torch.from_numpy(y_f_tr).long()),
            batch_size=256,
            shuffle=True,
        )
        X_va_p_t = torch.from_numpy(Xp_tr_n[va_p]).float().to(device)
        X_va_m_t = torch.from_numpy(Xm_tr_n[va_m]).float().to(device)

        model = VocalSarcasmMLP(Xp.shape[1], 2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=8e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)

        best_score = -1.0
        best_state, best_lg_p, best_lg_m = None, None, None
        for _ in range(35):
            model.train()
            for xb, yb in dl_tr:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                crit(model(xb), yb).backward()
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                lg_p = model(X_va_p_t).cpu().numpy()
                lg_m = model(X_va_m_t).cpu().numpy()
            score = 0.5 * roc_auc_score(yp_tr[va_p], softmax_np(lg_p, 1.0)[:, 1]) + 0.5 * roc_auc_score(ym_tr[va_m], softmax_np(lg_m, 1.0)[:, 1])
            if score > best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_lg_p, best_lg_m = lg_p, lg_m

        oof_p[va_p] = best_lg_p
        oof_m[va_m] = best_lg_m
        states.append(best_state)

    oof_comb = np.concatenate([oof_p, np.repeat(oof_m, 4, axis=0)], axis=0)
    y_oof_comb = np.concatenate([yp_tr, np.repeat(ym_tr, 4, axis=0)], axis=0)
    T = float(calibrate_temperature(oof_comb, y_oof_comb))
    print(f"Vokales Training fertig in {time.perf_counter() - t0:.1f}s (T={T:.2f}).")

    models = []
    for st in states:
        m = VocalSarcasmMLP(Xp.shape[1], 2)
        m.load_state_dict(st)
        m.eval()
        models.append(m)

    def predict_blind(X_raw: np.ndarray) -> np.ndarray:
        xn = torch.from_numpy((X_raw - mean) / std).float()
        with torch.no_grad():
            lg = np.mean([m(xn).numpy() for m in models], axis=0)
        return softmax_np(lg, T)

    p_oof_pod = softmax_np(oof_p, T)[:, 1].astype("float32")
    p_oof_mus = softmax_np(oof_m, T)[:, 1].astype("float32")
    probs_pod_te = predict_blind(Xp_te)
    probs_mus_te = predict_blind(Xm_te)

    print("\n=========================================================================")
    print("SÄULE 2: NUR STIMME (AUDIO-ONLY BLIND-TEST, 0 % CONTEXT LEAKAGE)")
    print("=========================================================================")
    res_pod = eval_split("PodSarc Audio-Only (Episoden 78–80)", probs_pod_te, yp_te)
    res_mus = eval_split("MUStARD++ Audio-Only (TV-Episoden-Blöcke)", probs_mus_te, ym_te)

    out_ckpt = CHECKPOINT_DIR / "vocal_sarcasm.pt"
    torch.save({
        "states": states,
        "mean": mean,
        "std": std,
        "classes": CLASSES,
        "in_dim": int(Xp.shape[1]),
        "temperature": T,
        "blind_podsarc": res_pod,
        "blind_mustard_pp": res_mus,
    }, out_ckpt)
    print(f"Gespeichert: {out_ckpt} ({out_ckpt.stat().st_size / 1024:.1f} KB)")

    out_oof = DATA_DIR / "vocal_sarcasm_oof_and_test.npz"
    np.savez(
        out_oof,
        pod_oof=p_oof_pod,
        pod_test=probs_pod_te[:, 1].astype("float32"),
        mus_oof=p_oof_mus,
        mus_test=probs_mus_te[:, 1].astype("float32"),
    )
    print(f"OOF & Blind-Test-Scores gespeichert: {out_oof}")

    save_results("vocal_sarcasm", {
        "modality": "audio_only",
        "in_dim": int(Xp.shape[1]),
        "temperature": T,
        "blind_podsarc_3_episodes": res_pod,
        "blind_mustard_pp_episodes": res_mus,
    })


if __name__ == "__main__":
    main()
