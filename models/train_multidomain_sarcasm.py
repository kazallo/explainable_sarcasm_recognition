"""Multi-Domain Sarkasmus-Meta-Training (PodSarc + MUStARD++) mit strenger Episoden-Trennung
nach dem Vorbild des PodSarc-Papers (0 % Context Leakage + natürliche Klassenverteilung im Test):

- PodSarc (11.024 Segmente, 30 Episoden 51..80):
    * Blind-Test: 3 komplette Podcast-Episoden am Stück (Episoden 78, 79, 80; n=1.026) in ihrer
      natürlichen Klassenverteilung abgeschnitten.
    * Training/Validierung: Episoden 51..77 (n=9.998), intern per 5-Fold GroupKFold streng nach
      ganzen Episoden getrennt.
- MUStARD++ (1.201 Clips):
    * Blind-Test: 20 % komplette TV-Episoden-/Szenen-Blöcke per GroupShuffleSplit abgeschnitten.
    * Training/Validierung: Übrige 80 % Blöcke, intern ebenfalls per 5-Fold GroupKFold getrennt.
"""

import json
import re
import shutil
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
from train_sarcasm_meta import CLASSES, SarcasmMetaMLP  # noqa: E402

PODSARC_TEST_EPISODES = {"78", "79", "80"}


def mustard_episode_group(key: str, show: str) -> str:
    """Gruppiert aufeinanderfolgende MUStARD++-Szenen derselben TV-Episode zusammen."""
    m_ep = re.match(r"^(\d+_S\d+E\d+)_", key)
    if m_ep:
        return m_ep.group(1)
    m_num = re.match(r"^(\d+)_(\d+)_", key)
    if m_num:
        return f"{show}_{m_num.group(1)}_{int(m_num.group(2)) // 25}"
    return f"{show}_{key}"


def eval_split(name: str, probs: np.ndarray, y: np.ndarray) -> dict:
    pred = probs.argmax(axis=1)
    acc = float(accuracy_score(y, pred))
    uar = float(balanced_accuracy_score(y, pred))
    f1 = float(f1_score(y, pred, average="macro"))
    auc = float(roc_auc_score(y, probs[:, 1]))
    n_sarc = int((y == 1).sum())
    n_non = int((y == 0).sum())
    print(f"\n--- {name} (n={len(y)}: {n_sarc} sarkastisch [{n_sarc/len(y)*100:.1f}%] / {n_non} nicht-sarkastisch [{n_non/len(y)*100:.1f}%]) ---")
    print(f"  Accuracy: {acc * 100:.2f}% | Balanced Acc (UAR): {uar * 100:.2f}% | Macro-F1: {f1 * 100:.2f}% | ROC-AUC: {auc:.4f}")
    print(classification_report(y, pred, target_names=CLASSES, digits=3))
    return {
        "n": int(len(y)),
        "n_sarcasm": n_sarc,
        "n_non_sarcasm": n_non,
        "accuracy": acc,
        "balanced_accuracy": uar,
        "macro_f1": f1,
        "auc": auc,
    }


def main() -> None:
    pod = np.load(DATA_DIR / "podsarc_fusion_nocontext_11024.npz")
    mus = np.load(DATA_DIR / "mustard_pp_fusion_nocontext.npz")
    Xp, yp = pod["X"].astype("float32"), pod["y"].astype("int64")
    Xm, ym = mus["X"].astype("float32"), mus["y"].astype("int64")

    # 1. PodSarc Episoden-IDs laden & 3 komplette Episoden (78, 79, 80) als Blind-Test abschneiden
    with open(DATA_DIR / "podsarc_annotations.json") as f:
        pod_raw = [r for r in json.load(f) if str(r.get("text", "")).strip()]
    assert len(pod_raw) == len(Xp), f"PodSarc Länge passt nicht: {len(pod_raw)} vs {len(Xp)}"
    pod_eps = np.array([str(r["nid"]).split("_")[0] for r in pod_raw])

    pod_te_mask = np.isin(pod_eps, list(PODSARC_TEST_EPISODES))
    pod_tr_mask = ~pod_te_mask
    Xp_tr, yp_tr, ep_p_tr = Xp[pod_tr_mask], yp[pod_tr_mask], pod_eps[pod_tr_mask]
    Xp_te, yp_te = Xp[pod_te_mask], yp[pod_te_mask]

    # 2. MUStARD++ Episoden-/Szenen-Gruppen bilden & 20 % komplette Gruppen als Blind-Test abschneiden
    with open(DATA_DIR / "mustard_pp_sarcasm.json") as f:
        mus_meta = json.load(f)
    mus_groups = np.array([
        mustard_episode_group(k, v.get("show", ""))
        for k, v in mus_meta.items()
        if (DATA_DIR / "mustard_pp_audio" / f"{k}.wav").exists()
    ])
    assert len(mus_groups) == len(Xm), f"MUStARD++ Länge passt nicht: {len(mus_groups)} vs {len(Xm)}"

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    m_tr_idx, m_te_idx = next(gss.split(Xm, ym, groups=mus_groups))
    Xm_tr, ym_tr, grp_m_tr = Xm[m_tr_idx], ym[m_tr_idx], mus_groups[m_tr_idx]
    Xm_te, ym_te = Xm[m_te_idx], ym[m_te_idx]

    # Normalisierung ausschließlich auf dem Trainings-Pool (mit 4x Domänen-Balance für MUStARD++)
    X_pool_weighted = np.concatenate([Xp_tr, np.repeat(Xm_tr, 4, axis=0)], axis=0)
    mean = X_pool_weighted.mean(axis=0).astype("float32")
    std = np.maximum(X_pool_weighted.std(axis=0), 1e-5).astype("float32")

    Xp_tr_n = (Xp_tr - mean) / std
    Xm_tr_n = (Xm_tr - mean) / std

    device = get_device()
    print(
        f"Starte 5-Fold Episoden-getrenntes Multi-Domain-Training auf {device}:\n"
        f"  PodSarc Train:   {len(Xp_tr)} Segmente ({len(np.unique(ep_p_tr))} komplette Episoden)\n"
        f"  PodSarc Test:    {len(Xp_te)} Segmente (3 komplette Episoden {sorted(PODSARC_TEST_EPISODES)}, natürliche Verteilung)\n"
        f"  MUStARD++ Train: {len(Xm_tr)} Clips ({len(np.unique(grp_m_tr))} Episoden-Blöcke, 4x Domänen-Balance)\n"
        f"  MUStARD++ Test:  {len(Xm_te)} Clips ({len(np.unique(mus_groups[m_te_idx]))} Episoden-Blöcke, 0 % Context Leakage)",
        flush=True,
    )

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

        ds_tr = TensorDataset(torch.from_numpy(X_f_tr).float(), torch.from_numpy(y_f_tr).long())
        dl_tr = DataLoader(ds_tr, batch_size=256, shuffle=True)

        X_va_p_t = torch.from_numpy(Xp_tr_n[va_p]).float().to(device)
        X_va_m_t = torch.from_numpy(Xm_tr_n[va_m]).float().to(device)

        model = SarcasmMetaMLP(X_f_tr.shape[1], 2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=8e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)

        best_score = -1.0
        best_state = None
        best_lg_p, best_lg_m = None, None

        for _ in range(40):
            model.train()
            for xb, yb in dl_tr:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                lg_p = model(X_va_p_t).cpu().numpy()
                lg_m = model(X_va_m_t).cpu().numpy()
            auc_p = roc_auc_score(yp_tr[va_p], softmax_np(lg_p, 1.0)[:, 1])
            auc_m = roc_auc_score(ym_tr[va_m], softmax_np(lg_m, 1.0)[:, 1])
            score = 0.5 * auc_p + 0.5 * auc_m
            if score > best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_lg_p, best_lg_m = lg_p, lg_m

        oof_p[va_p] = best_lg_p
        oof_m[va_m] = best_lg_m
        states.append(best_state)

    # Temperatur-Kalibrierung rein auf den Episoden-getrennten Out-of-Fold-Logits des Trainings-Pools
    oof_comb = np.concatenate([oof_p, np.repeat(oof_m, 4, axis=0)], axis=0)
    y_oof_comb = np.concatenate([yp_tr, np.repeat(ym_tr, 4, axis=0)], axis=0)
    T = float(calibrate_temperature(oof_comb, y_oof_comb))
    print(f"\nTraining abgeschlossen in {time.perf_counter() - t0:.1f}s (Kalibrierte Temperatur T={T:.2f}).")

    models = []
    for st in states:
        m = SarcasmMetaMLP(Xp.shape[1], 2)
        m.load_state_dict(st)
        m.eval()
        models.append(m)

    def predict_blind(X_raw: np.ndarray) -> np.ndarray:
        xn = torch.from_numpy((X_raw - mean) / std).float()
        with torch.no_grad():
            lg = np.mean([m(xn).numpy() for m in models], axis=0)
        return softmax_np(lg, T)

    probs_pod_te = predict_blind(Xp_te)
    probs_mus_te = predict_blind(Xm_te)
    probs_all_te = np.concatenate([probs_pod_te, probs_mus_te], axis=0)
    y_all_te = np.concatenate([yp_te, ym_te], axis=0)

    print("\n=========================================================================")
    print("EPISODEN-GETRENNTE BLIND-TEST ERGEBNISSE (0 % Context Leakage, 5-Fold)")
    print("=========================================================================")
    res_pod = eval_split("PodSarc Blind-Test (3 komplette Episoden 78–80)", probs_pod_te, yp_te)
    res_mus = eval_split("MUStARD++ Blind-Test (getrennte TV-Episoden-Blöcke)", probs_mus_te, ym_te)
    res_all = eval_split("Kombinierter Blind-Test (Beide Domänen)", probs_all_te, y_all_te)

    out_path = CHECKPOINT_DIR / "sarcasm_meta.pt"
    if out_path.exists():
        shutil.copy2(out_path, CHECKPOINT_DIR / "sarcasm_meta_podsarc_only.pt")

    torch.save({
        "states": states,
        "mean": mean,
        "std": std,
        "classes": CLASSES,
        "in_dim": int(Xp.shape[1]),
        "temperature": T,
        "train_corpus": "multidomain_episode_disjoint",
        "podsarc_test_episodes": sorted(PODSARC_TEST_EPISODES),
        "accuracy": res_all["accuracy"],
        "macro_f1": res_all["macro_f1"],
        "auc": res_all["auc"],
        "blind_podsarc": res_pod,
        "blind_mustard_pp": res_mus,
    }, out_path)
    print(f"\nGespeichert: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

    summary = {
        "protocol": "episode_and_scene_disjoint_natural_distribution",
        "podsarc_test_episodes": sorted(PODSARC_TEST_EPISODES),
        "temperature": T,
        "blind_podsarc_3_episodes": res_pod,
        "blind_mustard_pp_episodes": res_mus,
        "blind_combined": res_all,
    }
    save_results("multidomain_sarcasm_meta", summary)
    save_results("sarcasm_meta", {
        "protocol": "episode_and_scene_disjoint_natural_distribution",
        "accuracy": res_all["accuracy"],
        "macro_f1": res_all["macro_f1"],
        "auc": res_all["auc"],
        "podsarc_3ep_acc": res_pod["accuracy"],
        "podsarc_3ep_uar": res_pod["balanced_accuracy"],
        "podsarc_3ep_f1": res_pod["macro_f1"],
        "podsarc_3ep_auc": res_pod["auc"],
        "mustard_ep_acc": res_mus["accuracy"],
        "mustard_ep_uar": res_mus["balanced_accuracy"],
        "mustard_ep_f1": res_mus["macro_f1"],
        "mustard_ep_auc": res_mus["auc"],
        "temperature": T,
    })


if __name__ == "__main__":
    main()
