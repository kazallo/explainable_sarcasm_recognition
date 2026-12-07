"""Multi-Domain Sarkasmus-Meta-Training auf PodSarc + MUStARD++ mit strengem 80/20 Blind-Holdout.

Trainiert ein 5-Fold-Ensemble von SarcasmMetaMLP ausschließlich auf den 80 %-Trainings-Pools
beider Datensätze (PodSarc: n=8.819, MUStARD++: n=960, 4x balanciert gewichtet, damit beide
Sarkasmus-Arten – spöttischer Mock-Rant & klassische Antiphrase – gleichberechtigt gelernt werden)
und evaluiert anschließend 100 % blind auf den unberührten 20 %-Holdout-Sets (2.205 PodSarc + 241 MUStARD++).
"""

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
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "features"))

from common import CHECKPOINT_DIR, DATA_DIR, SEED, get_device, save_results  # noqa: E402
from train_best import calibrate_temperature, softmax_np  # noqa: E402
from train_sarcasm_meta import CLASSES, SarcasmMetaMLP  # noqa: E402


def eval_split(name: str, probs: np.ndarray, y: np.ndarray) -> dict:
    pred = probs.argmax(axis=1)
    acc = float(accuracy_score(y, pred))
    uar = float(balanced_accuracy_score(y, pred))
    f1 = float(f1_score(y, pred, average="macro"))
    auc = float(roc_auc_score(y, probs[:, 1]))
    print(f"\n--- {name} (n={len(y)}) ---")
    print(f"  Accuracy: {acc * 100:.2f}% | Balanced Acc (UAR): {uar * 100:.2f}% | Macro-F1: {f1 * 100:.2f}% | ROC-AUC: {auc:.4f}")
    print(classification_report(y, pred, target_names=CLASSES, digits=3))
    return {"n": int(len(y)), "accuracy": acc, "balanced_accuracy": uar, "macro_f1": f1, "auc": auc}


def main() -> None:
    pod = np.load(DATA_DIR / "podsarc_fusion_nocontext_11024.npz")
    mus = np.load(DATA_DIR / "mustard_pp_fusion_nocontext.npz")
    Xp, yp = pod["X"].astype("float32"), pod["y"].astype("int64")
    Xm, ym = mus["X"].astype("float32"), mus["y"].astype("int64")

    # Strenger 80/20 Split pro Datensatz — die 20 % Test-Daten werden erst ganz am Ende einmalig gesehen!
    Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(Xp, yp, test_size=0.20, stratify=yp, random_state=SEED)
    Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(Xm, ym, test_size=0.20, stratify=ym, random_state=SEED)

    # Normalisierung ausschließlich auf dem kombinierten Trainings-Pool (mit 4x Domänen-Gewichtung für MUStARD++)
    X_pool_weighted = np.concatenate([Xp_tr, np.repeat(Xm_tr, 4, axis=0)], axis=0)
    mean = X_pool_weighted.mean(axis=0).astype("float32")
    std = np.maximum(X_pool_weighted.std(axis=0), 1e-5).astype("float32")

    Xp_tr_n = (Xp_tr - mean) / std
    Xm_tr_n = (Xm_tr - mean) / std

    device = get_device()
    print(
        f"Starte 5-Fold Multi-Domain-Training auf {device}:\n"
        f"  Train-Pool: {len(Xp_tr)} PodSarc + {len(Xm_tr)} MUStARD++ (4x Domänen-Balance)\n"
        f"  Blind-Test: {len(Xp_te)} PodSarc + {len(Xm_te)} MUStARD++ (komplett unberührt!)",
        flush=True,
    )

    skf_p = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    skf_m = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    oof_p = np.zeros((len(Xp_tr), 2), dtype="float32")
    oof_m = np.zeros((len(Xm_tr), 2), dtype="float32")
    states = []
    t0 = time.perf_counter()

    for fold, ((tr_p, va_p), (tr_m, va_m)) in enumerate(zip(skf_p.split(Xp_tr_n, yp_tr), skf_m.split(Xm_tr_n, ym_tr))):
        torch.manual_seed(SEED + fold)
        np.random.seed(SEED + fold)

        # Wichtig: MUStARD++-Wiederholung findet NUR innerhalb von tr_m statt -> 0 Leakage in va_m!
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
            # Gleichgewichtete Domänen-Validierung auf beiden OOF-Validierungs-Teilen
            score = 0.5 * auc_p + 0.5 * auc_m
            if score > best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_lg_p, best_lg_m = lg_p, lg_m

        oof_p[va_p] = best_lg_p
        oof_m[va_m] = best_lg_m
        states.append(best_state)

    # Temperatur-Kalibrierung nur auf den Out-of-Fold-Logits des Trainings-Pools
    oof_comb = np.concatenate([oof_p, np.repeat(oof_m, 4, axis=0)], axis=0)
    y_oof_comb = np.concatenate([yp_tr, np.repeat(ym_tr, 4, axis=0)], axis=0)
    T = float(calibrate_temperature(oof_comb, y_oof_comb))
    print(f"\nTraining abgeschlossen in {time.perf_counter() - t0:.1f}s (Kalibrierte Temperatur T={T:.2f}).")

    # 5-Modell-Ensemble auf den komplett unberührten 20 %-Blind-Holdouts auswerten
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

    print("\n==================================================================")
    print("UNBERÜHRTE 20 % BLIND-HOLDOUT ERGEBNISSE (5-Fold-Ensemble)")
    print("==================================================================")
    res_pod = eval_split("PodSarc Blind-Holdout (Podcasts / Mikrofon)", probs_pod_te, yp_te)
    res_mus = eval_split("MUStARD++ Blind-Holdout (Sitcom-Ironie)", probs_mus_te, ym_te)
    res_all = eval_split("Gesamter Blind-Holdout (Beide Domänen)", probs_all_te, y_all_te)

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
        "train_corpus": "multidomain_podsarc_mustardpp_80pct",
        "accuracy": res_all["accuracy"],
        "macro_f1": res_all["macro_f1"],
        "auc": res_all["auc"],
        "blind_podsarc": res_pod,
        "blind_mustard_pp": res_mus,
    }, out_path)
    print(f"\nGespeichert: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

    summary = {
        "train_corpus": "multidomain_podsarc_mustardpp_80pct",
        "temperature": T,
        "blind_podsarc_holdout": res_pod,
        "blind_mustard_pp_holdout": res_mus,
        "blind_combined_holdout": res_all,
    }
    save_results("multidomain_sarcasm_meta", summary)
    save_results("sarcasm_meta", {
        "train_corpus": "multidomain_podsarc_mustardpp_80pct",
        "accuracy": res_all["accuracy"],
        "macro_f1": res_all["macro_f1"],
        "auc": res_all["auc"],
        "podsarc_holdout_acc": res_pod["accuracy"],
        "podsarc_holdout_auc": res_pod["auc"],
        "mustard_holdout_acc": res_mus["accuracy"],
        "mustard_holdout_auc": res_mus["auc"],
        "temperature": T,
        "n_test_total": res_all["n"],
    })


if __name__ == "__main__":
    main()
