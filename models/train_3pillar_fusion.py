"""Schritt 3: Transparente 3-Säulen-Late-Fusion (100 % erklärbar, 0 Blackbox-Embeddings!).

Kombiniert ausschließlich menschlich benannte, interpretierbare Signale:
  - Säule 1: P_text_sarcasm (2-Stufen ~97k Text-Sarkasmus-Transformer, OOF & Blind-Test)
  - Säule 2: P_vocal_sarcasm (Vokaler Sarkasmus-Indikator aus Audio/Prosodie, OOF & Blind-Test)
  - Säule 3: Stimme-vs-Text-Bruch (Valenz-Lücke, wörtliche Text- & Stimm-Emotionen, Innerer Text-Kontrast,
             Deadpan/Theatralisch, Hyperbel, Weltwissen-LLM, Rhetorik, Stimmverlauf 1. vs. 2. Satzhälfte)
  + Interaktionen: P_text * P_vocal, |P_text - P_vocal|, Hyperbel * Deadpan

Trainiert per 5-Fold Episoden-getrenntem Stacking (0 % Context Leakage) und druckt die komplette
wissenschaftliche Ablations-Tabelle:
  Nur Stimme (Säule 2) vs. Nur Text (Säule 1) vs. 3-Säulen-Late-Fusion (MLP & Ensemble).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "features"))

from common import CHECKPOINT_DIR, DATA_DIR, SEED, get_device, save_results  # noqa: E402
from train_best import calibrate_temperature, softmax_np  # noqa: E402
from train_multidomain_sarcasm import PODSARC_TEST_EPISODES, eval_split, mustard_episode_group  # noqa: E402
from train_sarcasm_meta import CLASSES  # noqa: E402

# Indizes der 29 interpretierbaren Basis-Signale aus X[:, :33] (ohne rohes HNR/Jitter/Shimmer/Rate 20..23 -> schon im Vokalen Experten!)
EXPLICIT_SUB_COLS = [
    0, 1, 2, 3,          # Stimm-Emotion (anger, joy, neutral, sadness)
    4, 5, 6,             # Stimm-VAD (arousal, dominance, valence)
    7, 8, 9, 10, 11,     # Wörtliche Text-Emotion & Text-Valenz (roberta-large)
    12, 13,              # Innerer Text-Kontrast & Valenz-Sprung im Satz
    14, 15, 16,          # Prosodie-Stil (deadpan, natural, theatrical)
    17, 18, 19,          # Hyperbel, Weltwissen-LLM, Rhetorische Frage
    24, 25, 26,          # Valenz-Lücke (gap, |gap|, hyperbel*deadpan)
    27, 28, 29, 30, 31, 32,  # Stimmverlauf (1. vs. 2. Satzhälfte)
]

PILLAR_FEATURE_NAMES = [
    "P_text_sarcasm", "P_vocal_sarcasm", "P_text*P_vocal", "|P_text-P_vocal|",
    "v_anger", "v_joy", "v_neutral", "v_sadness",
    "v_arousal", "v_dominance", "v_valence",
    "t_anger", "t_joy", "t_neutral", "t_sadness", "t_valence",
    "text_contrast_prob", "text_valence_jump",
    "deadpan", "natural", "theatrical",
    "hyperbole", "llm_commonsense", "rhetorical",
    "valence_gap", "abs_valence_gap", "hyperbole_x_deadpan",
    "f0_half_diff", "f0_std_half_diff", "rms_half_diff", "rate_half_diff", "f0_slope", "f0_end_diff",
]


def build_3pillar_matrix(X_full: np.ndarray, p_text: np.ndarray, p_vocal: np.ndarray) -> np.ndarray:
    pt = p_text.reshape(-1, 1).astype("float32")
    pv = p_vocal.reshape(-1, 1).astype("float32")
    inter = np.concatenate([pt, pv, pt * pv, np.abs(pt - pv)], axis=1)
    return np.concatenate([inter, X_full[:, EXPLICIT_SUB_COLS].astype("float32")], axis=1).astype("float32")


class ThreePillarFusionMLP(nn.Module):
    """Kompaktes, vollständig erklärbares 3-Säulen-Late-Fusion-MLP (33 -> 32 -> 16 -> 2)."""

    def __init__(self, in_dim: int = 33, n_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(32, 16),
            nn.LayerNorm(16),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(16, n_classes),
        )
        # Direkter linearer Skip über die Kern-Signale (Text-Sarkasmus, Vokal-Sarkasmus, Valenz-Gap, LLM)
        self.skip = nn.Linear(in_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + 0.35 * self.skip(x)


def main() -> None:
    pod = np.load(DATA_DIR / "podsarc_fusion_nocontext_11024.npz")
    mus = np.load(DATA_DIR / "mustard_pp_fusion_nocontext.npz")
    Xp_raw, yp = pod["X"].astype("float32"), pod["y"].astype("int64")
    Xm_raw, ym = mus["X"].astype("float32"), mus["y"].astype("int64")

    txt_s = np.load(DATA_DIR / "text_sarcasm_oof_and_test.npz")
    voc_s = np.load(DATA_DIR / "vocal_sarcasm_oof_and_test.npz")

    with open(DATA_DIR / "podsarc_annotations.json") as f:
        pod_raw = [r for r in json.load(f) if str(r.get("text", "")).strip()]
    pod_eps = np.array([str(r["nid"]).split("_")[0] for r in pod_raw])
    pod_te_mask = np.isin(pod_eps, list(PODSARC_TEST_EPISODES))
    pod_tr_mask = ~pod_te_mask

    with open(DATA_DIR / "mustard_pp_sarcasm.json") as f:
        mus_meta = json.load(f)
    mus_groups = np.array([
        mustard_episode_group(k, v.get("show", ""))
        for k, v in mus_meta.items()
        if (DATA_DIR / "mustard_pp_audio" / f"{k}.wav").exists()
    ])
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    m_tr_idx, m_te_idx = next(gss.split(Xm_raw, ym, groups=mus_groups))

    # 1. Einzel-Säulen direkt auf denselben Blind-Test-Sets bewerten
    yp_tr, yp_te, ep_p_tr = yp[pod_tr_mask], yp[pod_te_mask], pod_eps[pod_tr_mask]
    ym_tr, ym_te, grp_m_tr = ym[m_tr_idx], ym[m_te_idx], mus_groups[m_tr_idx]

    pt_pod_te = np.stack([1.0 - txt_s["pod_test"], txt_s["pod_test"]], axis=1)
    pt_mus_te = np.stack([1.0 - txt_s["mus_test"], txt_s["mus_test"]], axis=1)
    pv_pod_te = np.stack([1.0 - voc_s["pod_test"], voc_s["pod_test"]], axis=1)
    pv_mus_te = np.stack([1.0 - voc_s["mus_test"], voc_s["mus_test"]], axis=1)

    print("=========================================================================")
    print("EINZEL-SÄULEN BLIND-TESTS (0 % CONTEXT LEAKAGE)")
    print("=========================================================================")
    r_voc_p = eval_split("Säule 2 – NUR STIMME: PodSarc (Episoden 78–80)", pv_pod_te, yp_te)
    r_voc_m = eval_split("Säule 2 – NUR STIMME: MUStARD++ (TV-Blöcke)", pv_mus_te, ym_te)
    r_txt_p = eval_split("Säule 1 – NUR TEXT (~97k 2-Stufen): PodSarc (Episoden 78–80)", pt_pod_te, yp_te)
    r_txt_m = eval_split("Säule 1 – NUR TEXT (~97k 2-Stufen): MUStARD++ (TV-Blöcke)", pt_mus_te, ym_te)

    # 2. 3-Säulen-Matrix bauen (33 rein interpretierbare Features!)
    Xp_tr_3 = build_3pillar_matrix(Xp_raw[pod_tr_mask], txt_s["pod_oof"], voc_s["pod_oof"])
    Xp_te_3 = build_3pillar_matrix(Xp_raw[pod_te_mask], txt_s["pod_test"], voc_s["pod_test"])
    Xm_tr_3 = build_3pillar_matrix(Xm_raw[m_tr_idx], txt_s["mus_oof"], voc_s["mus_oof"])
    Xm_te_3 = build_3pillar_matrix(Xm_raw[m_te_idx], txt_s["mus_test"], voc_s["mus_test"])

    X_pool_w = np.concatenate([Xp_tr_3, np.repeat(Xm_tr_3, 4, axis=0)], axis=0)
    mean = X_pool_w.mean(axis=0).astype("float32")
    std = np.maximum(X_pool_w.std(axis=0), 1e-5).astype("float32")

    Xp_tr_n = (Xp_tr_3 - mean) / std
    Xm_tr_n = (Xm_tr_3 - mean) / std
    Xp_te_n = (Xp_te_3 - mean) / std
    Xm_te_n = (Xm_te_3 - mean) / std

    # 3. 5-Fold Episoden-getrenntes Training (3-Säulen-MLP + Logistic/HGB Vergleich)
    gkf_p = GroupKFold(n_splits=5)
    gkf_m = GroupKFold(n_splits=5)
    oof_p = np.zeros((len(Xp_tr_3), 2), dtype="float32")
    oof_m = np.zeros((len(Xm_tr_3), 2), dtype="float32")
    states = []
    hgb_p_te_l, hgb_m_te_l = [], []
    t0 = time.perf_counter()

    for fold, ((tr_p, va_p), (tr_m, va_m)) in enumerate(
        zip(gkf_p.split(Xp_tr_n, yp_tr, groups=ep_p_tr), gkf_m.split(Xm_tr_n, ym_tr, groups=grp_m_tr))
    ):
        torch.manual_seed(SEED + fold)
        np.random.seed(SEED + fold)

        X_f_tr = np.concatenate([Xp_tr_n[tr_p], np.repeat(Xm_tr_n[tr_m], 4, axis=0)], axis=0)
        y_f_tr = np.concatenate([yp_tr[tr_p], np.repeat(ym_tr[tr_m], 4, axis=0)], axis=0)

        # a) 3-Säulen-MLP
        dl_tr = DataLoader(TensorDataset(torch.from_numpy(X_f_tr).float(), torch.from_numpy(y_f_tr).long()), batch_size=256, shuffle=True)
        X_va_p_t = torch.from_numpy(Xp_tr_n[va_p]).float()
        X_va_m_t = torch.from_numpy(Xm_tr_n[va_m]).float()

        model = ThreePillarFusionMLP(Xp_tr_3.shape[1], 2)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)
        crit = nn.CrossEntropyLoss(label_smoothing=0.03)

        best_s, best_st, best_lp, best_lm = -1.0, None, None, None
        for _ in range(45):
            model.train()
            for xb, yb in dl_tr:
                opt.zero_grad()
                crit(model(xb), yb).backward()
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                lp = model(X_va_p_t).numpy()
                lm = model(X_va_m_t).numpy()
            s = 0.5 * roc_auc_score(yp_tr[va_p], softmax_np(lp, 1.0)[:, 1]) + 0.5 * roc_auc_score(ym_tr[va_m], softmax_np(lm, 1.0)[:, 1])
            if s > best_s:
                best_s, best_st, best_lp, best_lm = s, {k: v.clone() for k, v in model.state_dict().items()}, lp, lm

        oof_p[va_p] = best_lp
        oof_m[va_m] = best_lm
        states.append(best_st)

        # b) Gradient Boosted Trees als Ensemble-Partner
        hgb = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=150, l2_regularization=2.0, random_state=SEED + fold)
        hgb.fit(X_f_tr, y_f_tr)
        hgb_p_te_l.append(hgb.predict_proba(Xp_te_n))
        hgb_m_te_l.append(hgb.predict_proba(Xm_te_n))

    oof_comb = np.concatenate([oof_p, np.repeat(oof_m, 4, axis=0)], axis=0)
    y_oof_comb = np.concatenate([yp_tr, np.repeat(ym_tr, 4, axis=0)], axis=0)
    T = float(calibrate_temperature(oof_comb, y_oof_comb))

    models = []
    for st in states:
        m = ThreePillarFusionMLP(Xp_tr_3.shape[1], 2)
        m.load_state_dict(st)
        m.eval()
        models.append(m)

    with torch.no_grad():
        mlp_p_te = softmax_np(np.mean([m(torch.from_numpy(Xp_te_n).float()).numpy() for m in models], axis=0), T)
        mlp_m_te = softmax_np(np.mean([m(torch.from_numpy(Xm_te_n).float()).numpy() for m in models], axis=0), T)

    hgb_p_te = np.mean(hgb_p_te_l, axis=0)
    hgb_m_te = np.mean(hgb_m_te_l, axis=0)

    ens_p_te = 0.60 * mlp_p_te + 0.40 * hgb_p_te
    ens_m_te = 0.60 * mlp_m_te + 0.40 * hgb_m_te

    print(f"\n3-Säulen-Training fertig in {time.perf_counter()-t0:.1f}s (T={T:.2f}).")
    print("\n=========================================================================")
    print("TRANSPARENTE 3-SÄULEN-LATE-FUSION (33 ERKLÄRBARE SIGNALE, 0 BLACKBOX)")
    print("=========================================================================")
    r_3p_p = eval_split("3-Säulen-MLP: PodSarc (Episoden 78–80)", mlp_p_te, yp_te)
    r_3p_m = eval_split("3-Säulen-MLP: MUStARD++ (TV-Blöcke)", mlp_m_te, ym_te)
    r_ens_p = eval_split("3-Säulen-Ensemble (MLP+HGB): PodSarc (Episoden 78–80)", ens_p_te, yp_te)
    r_ens_m = eval_split("3-Säulen-Ensemble (MLP+HGB): MUStARD++ (TV-Blöcke)", ens_m_te, ym_te)

    # Kombiniert über alle 1.286 Blind-Test-Clips
    y_all = np.concatenate([yp_te, ym_te])
    r_3p_all = eval_split("3-Säulen-MLP: KOMBINIERT (PodSarc + MUStARD++, n=1286)", np.concatenate([mlp_p_te, mlp_m_te]), y_all)

    out_ckpt = CHECKPOINT_DIR / "sarcasm_3pillar.pt"
    torch.save({
        "states": states,
        "mean": mean,
        "std": std,
        "classes": CLASSES,
        "feature_names": PILLAR_FEATURE_NAMES,
        "in_dim": int(Xp_tr_3.shape[1]),
        "temperature": T,
        "blind_podsarc": r_3p_p,
        "blind_mustard_pp": r_3p_m,
        "blind_combined": r_3p_all,
    }, out_ckpt)
    print(f"\nGespeichert: {out_ckpt} ({out_ckpt.stat().st_size / 1024:.1f} KB)")

    save_results("sarcasm_3pillar_ablation", {
        "protocol": "episode_disjoint_3pillar_late_fusion",
        "vocal_only": {"podsarc": r_voc_p, "mustard_pp": r_voc_m},
        "text_only_97k": {"podsarc": r_txt_p, "mustard_pp": r_txt_m},
        "fusion_3pillar_mlp": {"podsarc": r_3p_p, "mustard_pp": r_3p_m, "combined": r_3p_all},
        "fusion_3pillar_ensemble": {"podsarc": r_ens_p, "mustard_pp": r_ens_m},
    })


if __name__ == "__main__":
    main()
