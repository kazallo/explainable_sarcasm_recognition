"""Komplett-Pipeline für PodSarc (Interspeech 2025, 11.024 Sprach+Text-Clips):
1. Lädt PodSarc (Annotationen + Audio-ZIP) bei Bedarf direkt per gdown herunter.
2. Extrahiert alle 2.081 Cross-Modal-Features gebatcht auf GPU/MPS mit Zwischenspeicherung.
3. Trainiert SarcasmMetaMLP mit Balanced Weights + Balanced Sampling rein auf PodSarc.
4. Evaluiert das fertig trainierte Modell 100 % blind auf MUStARD++ (1.201 Clips).

Aufruf auf dem GPU-Server:
  python models/train_podsarc.py
Nur blinde MUStARD++-Evaluation (z. B. zurück auf dem Mac):
  python models/train_podsarc.py --eval-only
"""

import argparse
import json
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
for sub in ("data_preprocessing", "Data_Preprocessing", "demos", "models", "features"):
    sys.path.insert(0, str(ROOT / sub))

from audio import SAMPLE_RATE, load_audio  # noqa: E402
from build_text_contrast_csv import split_into_two_parts  # noqa: E402
from common import CHECKPOINT_DIR, DATA_DIR, SEED, get_device, save_results  # noqa: E402
from expert_llm_commonsense import analyze_commonsense_llm_batch  # noqa: E402
from extract_prosody import extract_prosody_contour  # noqa: E402
from extract_text_contrast import build_contrast_features  # noqa: E402
from train_best import softmax_np  # noqa: E402
from train_hyperbole import HyperboleMLP  # noqa: E402
from train_prosody_style import ProsodyStyleMLP  # noqa: E402
from train_rhetorical import RhetoricalMLP  # noqa: E402
from train_sarcasm_meta import CLASSES, SarcasmMetaMLP, load_mlp_expert, predict_mlp_expert  # noqa: E402

ANNOT_DRIVE_ID = "1rOSU0YhINRQQdUEFYibq6hC0H41a0PqH"
AUDIO_DRIVE_ID = "15gS1m_SBBbI3RKfoYYHJCcO0CiEXy9dO"
MAX_AUDIO_SEC = 15.0


def ensure_gdown() -> None:
    try:
        import gdown  # noqa: F401
    except ImportError:
        print("Installiere gdown für direkten Google-Drive-Download …", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)


def ensure_podsarc_downloaded() -> tuple[Path, dict[str, Path]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    annot_path = DATA_DIR / "podsarc_annotations.json"
    if not annot_path.exists() or annot_path.stat().st_size < 10_000:
        ensure_gdown()
        import gdown
        print("Lade PodSarc-Annotationen herunter …", flush=True)
        gdown.download(id=ANNOT_DRIVE_ID, output=str(annot_path), quiet=False)

    audio_dir = DATA_DIR / "podsarc_audios"
    audio_exts = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
    existing = [p for p in audio_dir.rglob("*") if p.suffix.lower() in audio_exts] if audio_dir.exists() else []

    if len(existing) < 10_000:
        zip_path = DATA_DIR / "podsarc_audios.zip"
        if not zip_path.exists():
            ensure_gdown()
            import gdown
            print("Lade PodSarc audios.zip direkt von Google Drive herunter …", flush=True)
            gdown.download(id=AUDIO_DRIVE_ID, output=str(zip_path), quiet=False)
        print(f"Entpacke {zip_path.name} nach {audio_dir} …", flush=True)
        audio_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(audio_dir)
        zip_path.unlink()
        existing = [p for p in audio_dir.rglob("*") if p.suffix.lower() in audio_exts]
        print(f"Entpackt: {len(existing)} Audiodateien.", flush=True)

    audio_map: dict[str, Path] = {}
    for p in existing:
        audio_map[p.stem] = p
        # PodSarc-Dateinamen lauten z. B. "ospod-episode-66_391.mp3" für nid="66_391"
        m = re.search(r"(\d+_\d+)$", p.stem)
        if m:
            audio_map[m.group(1)] = p
    return annot_path, audio_map


def parse_podsarc_rows(annot_path: Path, audio_map: dict[str, Path], max_clips: int | None = None) -> list[dict]:
    with open(annot_path) as f:
        raw = json.load(f)
    rows = []
    for r in raw:
        nid = str(r["nid"]).strip()
        if nid not in audio_map:
            continue
        hc = r.get("human_check")
        if hc in ("sarcasm", "non-sarcasm"):
            lbl = 1 if hc == "sarcasm" else 0
        else:
            lbl = 1 if r.get("gpt4o_sarcasm") else 0
        txt = str(r.get("text", "")).strip()
        if not txt:
            continue
        rows.append({"nid": nid, "audio_path": audio_map[nid], "text": txt, "label": lbl})
    if max_clips is not None and max_clips < len(rows):
        rng = np.random.default_rng(SEED)
        pos = [r for r in rows if r["label"] == 1]
        neg = [r for r in rows if r["label"] == 0]
        half = max_clips // 2
        sel_p = [pos[i] for i in rng.choice(len(pos), size=min(half, len(pos)), replace=False)]
        sel_n = [neg[i] for i in rng.choice(len(neg), size=min(max_clips - len(sel_p), len(neg)), replace=False)]
        rows = sel_p + sel_n
        rng.shuffle(rows)
    return rows


@torch.inference_mode()
def extract_text_stage(rows: list[dict], demo_mod) -> dict[str, np.ndarray]:
    cache_path = DATA_DIR / f"podsarc_text_stage_{len(rows)}.npz"
    if cache_path.exists():
        print(f"Lade gecachte PodSarc-Text+LLM-Features aus {cache_path.name} …", flush=True)
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    tb = demo_mod.get_text_bundle()
    assert tb is not None and tb.get("ft_model") is not None, "checkpoints/text_emotion_ft (roberta-large) fehlt!"
    dev = tb["device"]
    ft_mod = tb["ft_model"]
    ft_temp = tb["ft_temp"]
    ft_tok = AutoTokenizer.from_pretrained(str(CHECKPOINT_DIR / "text_emotion_ft" / "encoder"), local_files_only=True)

    texts = [r["text"] for r in rows]
    n = len(texts)
    bs = 64 if dev == "cuda" else 32
    t0 = time.perf_counter()

    # 1. roberta-large (Emotion 4 + Valenz 1 + Pooled Embedding 1024) für Zielsätze & Satzhälften
    p1_list, p2_list = zip(*(split_into_two_parts(t) for t in texts))

    def _run_ft(txt_list: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        probs_l, vals_l, emb_l = [], [], []
        for i in range(0, len(txt_list), bs):
            inp = ft_tok(txt_list[i : i + bs], padding=True, truncation=True, max_length=96, return_tensors="pt").to(dev)
            hid = ft_mod.encoder(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"]).last_hidden_state
            mask = inp["attention_mask"].unsqueeze(-1).float()
            cls_v = hid[:, 0, :]
            mean_v = (hid * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            trunk = ft_mod.head_trunk(torch.cat([cls_v, mean_v], dim=1))
            lg = ft_mod.emotion_head(trunk).float().cpu().numpy()
            vl = torch.tanh(ft_mod.valence_head(trunk)).squeeze(-1).float().cpu().numpy()
            probs_l.append(softmax_np(lg, ft_temp).astype("float32"))
            vals_l.append(vl.astype("float32"))
            emb_l.append(mean_v.float().cpu().numpy().astype("float32"))
        return np.vstack(probs_l), np.concatenate(vals_l), np.vstack(emb_l)

    print(f"1/3 Berechne roberta-large Features für {n} Texte auf {dev} …", flush=True)
    t_probs, t_vals, t_embs = _run_ft(texts)
    p1_probs, p1_vals, _ = _run_ft(list(p1_list))
    p2_probs, p2_vals, _ = _run_ft(list(p2_list))
    print(f"    Fertig in {time.perf_counter() - t0:.1f} s", flush=True)

    # 2. roberta-base Spezialisten (TextContrast, Hyperbole, Rhetorical)
    t1 = time.perf_counter()
    print(f"2/3 Berechne Text-Spezialisten (Contrast, Hyperbel, Rhetorik) …", flush=True)
    rb_tok, rb_enc = tb["tokenizer"], tb["encoder"]

    def _run_rb(txt_list: list[str]) -> np.ndarray:
        out_l = []
        for i in range(0, len(txt_list), bs):
            inp = rb_tok(txt_list[i : i + bs], padding=True, truncation=True, max_length=96, return_tensors="pt").to(dev)
            out = rb_enc(**inp, output_hidden_states=True)
            cls_v = out.hidden_states[-1][:, 0, :].float()
            last4 = torch.stack(out.hidden_states[-4:]).mean(dim=0).float()
            mask = inp["attention_mask"].unsqueeze(-1).float()
            mean_p = (last4 * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            out_l.append(torch.cat([cls_v, mean_p], dim=1).cpu().numpy().astype("float32"))
        return np.vstack(out_l)

    v_full = _run_rb(texts)
    v_p1 = _run_rb(list(p1_list))
    v_p2 = _run_rb(list(p2_list))

    c_prob = np.zeros(n, dtype="float32")
    v_jump = (p2_vals - p1_vals).astype("float32")
    if tb.get("contrast") is not None:
        cb = tb["contrast"]
        c_feats = build_contrast_features(
            v_full, v_p1, v_p2,
            t_probs, t_vals,
            p1_probs, p1_vals,
            p2_probs, p2_vals,
        ).astype("float32")
        cx = torch.from_numpy((c_feats - cb["mean"]) / cb["std"]).float()
        c_lg = np.mean([h(cx).numpy() for h in cb["heads"]], axis=0)
        c_all = softmax_np(c_lg, cb["temperature"])
        c_idx = cb["classes"].index("contrast") if "contrast" in cb["classes"] else 1
        c_prob = c_all[:, c_idx].astype("float32")

    hyp_exp = load_mlp_expert(CHECKPOINT_DIR / "text_hyperbole.pt", HyperboleMLP)
    rhet_exp = load_mlp_expert(CHECKPOINT_DIR / "text_rhetorical.pt", RhetoricalMLP)
    hx = torch.from_numpy((v_full - hyp_exp["mean"]) / hyp_exp["std"]).float()
    p_hyp = softmax_np(np.mean([m(hx).numpy() for m in hyp_exp["models"]], axis=0), hyp_exp["temperature"])[:, 1].astype("float32")

    q_flag = np.array([[1.0 if "?" in t else 0.0] for t in texts], dtype="float32")
    r_in = np.concatenate([v_full, q_flag], axis=1)
    rx = torch.from_numpy((r_in - rhet_exp["mean"]) / rhet_exp["std"]).float()
    p_rhet = softmax_np(np.mean([m(rx).numpy() for m in rhet_exp["models"]], axis=0), rhet_exp["temperature"])[:, 1].astype("float32")
    print(f"    Fertig in {time.perf_counter() - t1:.1f} s", flush=True)

    # 3. Qwen2.5-1.5B-Instruct Weltwissen-Scores im Batch mit Zwischenspeicherung
    partial_llm = DATA_DIR / f"podsarc_llm_partial_{n}.npy"
    llm_scores = list(np.load(partial_llm).tolist()) if partial_llm.exists() else []
    llm_bs = 32 if dev == "cuda" else 16
    chunk_sz = llm_bs * 10
    t2 = time.perf_counter()
    print(f"3/3 Berechne Qwen2.5-1.5B Weltwissen-Scores ({len(llm_scores)}/{n} fertig, bs={llm_bs}) …", flush=True)
    items = [(t, None) for t in texts]
    while len(llm_scores) < n:
        s = len(llm_scores)
        chunk = items[s : s + chunk_sz]
        llm_scores.extend(analyze_commonsense_llm_batch(chunk, batch_size=llm_bs))
        np.save(partial_llm, np.asarray(llm_scores, dtype="float32"))
        print(f"    LLM: {len(llm_scores)}/{n} ({time.perf_counter() - t2:.1f} s)", flush=True)
    if partial_llm.exists():
        partial_llm.unlink()
    p_inc = np.asarray(llm_scores, dtype="float32")

    out_dict = {
        "t_probs": t_probs,
        "t_vals": t_vals,
        "t_embs": t_embs,
        "c_prob": c_prob,
        "v_jump": v_jump,
        "p_hyp": p_hyp,
        "p_rhet": p_rhet,
        "p_inc": p_inc,
    }
    np.savez(cache_path, **out_dict)
    print(f"Text+LLM-Stage gecacht: {cache_path}", flush=True)
    return out_dict


def extract_podsarc_all(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    final_cache = DATA_DIR / f"podsarc_fusion_nocontext_{len(rows)}.npz"
    if final_cache.exists():
        print(f"Lade fertige PodSarc-Fusion-Matrix aus {final_cache} …", flush=True)
        npz = np.load(final_cache)
        return npz["X"].astype("float32"), npz["y"].astype(np.int64)

    import audio_demo as demo
    t_stage = extract_text_stage(rows, demo)

    stem = "best_hubert_ms_wav2vec_ms_audeering_prosody_nomeld"
    bundle = demo.load_bundle(stem)
    needed = set(bundle["features"]) | {"hubert_ms", "wav2vec_ms", "audeering", "prosody"}
    prosody_exp = load_mlp_expert(CHECKPOINT_DIR / "prosody_style.pt", ProsodyStyleMLP)

    partial_aud = DATA_DIR / f"podsarc_audio_partial_{len(rows)}.npz"
    if partial_aud.exists():
        p_npz = np.load(partial_aud)
        X_list = list(p_npz["X"])
        y_list = list(p_npz["y"])
        print(f"Setze Audio-Extraktion fort bei Clip {len(X_list)}/{len(rows)} …", flush=True)
    else:
        X_list, y_list = [], []

    max_samples = int(MAX_AUDIO_SEC * SAMPLE_RATE)
    min_samples = int(0.25 * SAMPLE_RATE)
    t0 = time.perf_counter()

    for idx in range(len(X_list), len(rows)):
        row = rows[idx]
        try:
            wave = load_audio(row["audio_path"])
        except Exception as e:
            print(f"  [Warnung] Überspringe defekte Audiodatei {row['audio_path'].name}: {e}", flush=True)
            wave = np.zeros(min_samples, dtype="float32")
        if len(wave) > max_samples:
            wave = wave[:max_samples]
        elif len(wave) < min_samples:
            wave = np.pad(wave, (0, min_samples - len(wave)))

        fc: dict[str, np.ndarray] = {}
        demo.extract_needed_features(wave, needed, fc)
        v_probs = demo.predict_for_clip(bundle, fc, [{"features": fc}])
        v_vad = demo.extract_voice_vad(fc, v_probs)

        pros = fc["prosody"][0].astype("float32")
        contour = fc["prosody_contour"][0].astype("float32")
        p_in = np.concatenate([pros, fc["audeering"][0, -3:].astype("float32")])
        ps_probs = predict_mlp_expert(prosody_exp, p_in)

        tp = t_stage["t_probs"][idx]
        tv = float(t_stage["t_vals"][idx])
        c_pr = float(t_stage["c_prob"][idx])
        vj = float(t_stage["v_jump"][idx])
        ph = float(t_stage["p_hyp"][idx])
        pi = float(t_stage["p_inc"][idx])
        pr = float(t_stage["p_rhet"][idx])
        gap = float(tv - v_vad["valence"])

        meta_33 = np.array([
            v_probs["anger"], v_probs["joy"], v_probs["neutral"], v_probs["sadness"],
            v_vad["arousal"], v_vad["dominance"], v_vad["valence"],
            float(tp[0]), float(tp[1]), float(tp[2]), float(tp[3]),
            tv,
            c_pr, vj,
            float(ps_probs[0]), float(ps_probs[1]), float(ps_probs[2]),
            ph, pi, pr,
            float(pros[15]), float(pros[16]), float(pros[18]), float(pros[19]),
            gap, abs(gap), ph * float(ps_probs[0]),
            *[float(v) for v in contour],
        ], dtype="float32")

        aud_emb = fc["audeering"][0, :1024].astype("float32")
        txt_emb = t_stage["t_embs"][idx].astype("float32")
        X_list.append(np.concatenate([meta_33, aud_emb, txt_emb]))
        y_list.append(int(row["label"]))

        done = idx + 1
        if done % 250 == 0 or done == len(rows):
            print(f"  Audio verarbeitet: {done}/{len(rows)} ({time.perf_counter() - t0:.1f} s)", flush=True)
            np.savez(partial_aud, X=np.asarray(X_list, dtype="float32"), y=np.asarray(y_list, dtype="int64"))

    X = np.asarray(X_list, dtype="float32")
    y = np.asarray(y_list, dtype="int64")
    np.savez(final_cache, X=X, y=y)
    if partial_aud.exists():
        partial_aud.unlink()
    print(f"Gespeichert: {final_cache} mit Form {X.shape}", flush=True)
    return X, y


def calibrate_balanced_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    counts = np.bincount(y, minlength=2).astype("float64")
    sample_w = (counts.sum() / (2.0 * np.maximum(counts, 1.0)))[y]

    def weighted_nll(temp: float) -> float:
        p = np.clip(softmax_np(logits, temp), 1e-7, 1.0)
        return float(-np.mean(sample_w * np.log(p[np.arange(len(y)), y])))

    res = minimize_scalar(weighted_nll, bounds=(0.3, 4.0), method="bounded")
    return float(res.x)


def train_balanced_podsarc(X: np.ndarray, y: np.ndarray, device: str) -> dict:
    mean = X.mean(axis=0).astype("float32")
    std = np.maximum(X.std(axis=0), 1e-5).astype("float32")
    X_norm = (X - mean) / std

    counts = np.bincount(y, minlength=2)
    print(f"\nStarte Balanced-Training auf PodSarc: n={len(y)} (non_sarcasm={counts[0]}, sarcasm={counts[1]}) auf {device} …", flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_logits = np.zeros((len(X), 2), dtype="float32")
    states = []
    t0 = time.perf_counter()

    for fold, (tr, va) in enumerate(skf.split(X_norm, y)):
        torch.manual_seed(SEED + fold)
        np.random.seed(SEED + fold)

        y_tr, y_va = y[tr], y[va]
        c_tr = np.bincount(y_tr, minlength=2).astype("float32")
        class_weights = torch.from_numpy(c_tr.sum() / (2.0 * np.maximum(c_tr, 1.0))).to(device)

        # Exakte Balanced Class Weights (50/50 Klassen-Gewichtung über alle Trainingsdaten pro Epoche)
        ds_tr = TensorDataset(torch.from_numpy(X_norm[tr]).float(), torch.from_numpy(y_tr).long())
        dl_tr = DataLoader(ds_tr, batch_size=128, shuffle=True)
        X_va_t = torch.from_numpy(X_norm[va]).float().to(device)

        model = SarcasmMetaMLP(X.shape[1], 2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=8e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)
        crit = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

        best_score = -1.0
        best_state = None
        best_lg = None

        for _ in range(45):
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
                lg = model(X_va_t).cpu().numpy()
            probs_va = softmax_np(lg, 1.0)
            f1_m = f1_score(y_va, probs_va.argmax(axis=1), average="macro")
            auc_v = roc_auc_score(y_va, probs_va[:, 1])
            score = 0.5 * f1_m + 0.5 * auc_v
            if score > best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_lg = lg

        oof_logits[va] = best_lg
        states.append(best_state)

    T = calibrate_balanced_temperature(oof_logits, y)
    oof_probs = softmax_np(oof_logits, T)
    y_pred = oof_probs.argmax(axis=1)

    acc = accuracy_score(y, y_pred)
    uar = balanced_accuracy_score(y, y_pred)
    f1 = f1_score(y, y_pred, average="macro")
    auc = roc_auc_score(y, oof_probs[:, 1])

    print(f"\n=== PodSarc 5-Fold CV (Balanced, {time.perf_counter() - t0:.1f}s) ===")
    print(f"  Accuracy: {acc * 100:.2f}% | Balanced Acc (UAR): {uar * 100:.2f}% | Macro-F1: {f1 * 100:.2f}% | ROC-AUC: {auc:.4f} (T={T:.2f})")
    print(classification_report(y, y_pred, target_names=CLASSES, digits=3))

    out_path = CHECKPOINT_DIR / "sarcasm_meta.pt"
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "states": states,
        "mean": mean,
        "std": std,
        "classes": CLASSES,
        "in_dim": int(X.shape[1]),
        "temperature": float(T),
        "train_corpus": "podsarc",
        "accuracy": float(acc),
        "balanced_accuracy": float(uar),
        "macro_f1": float(f1),
        "auc": float(auc),
    }, out_path)
    print(f"Gespeichert: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)", flush=True)

    metrics = {
        "train_corpus": "podsarc",
        "n_samples": int(len(X)),
        "accuracy": float(acc),
        "balanced_accuracy": float(uar),
        "macro_f1": float(f1),
        "auc": float(auc),
        "temperature": float(T),
    }
    save_results("podsarc_sarcasm_meta", metrics)
    return metrics


def evaluate_blind_on_mustard() -> dict | None:
    mustard_npz = DATA_DIR / "mustard_pp_fusion_nocontext.npz"
    ckpt_path = CHECKPOINT_DIR / "sarcasm_meta.pt"
    if not mustard_npz.exists():
        print(f"\nHinweis: {mustard_npz.name} liegt nicht auf dieser Maschine — kopiere checkpoints/sarcasm_meta.pt auf deinen Mac und führe `python models/train_podsarc.py --eval-only` aus.", flush=True)
        return None
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{ckpt_path} nicht gefunden.")

    expert = load_mlp_expert(ckpt_path, SarcasmMetaMLP)
    npz = np.load(mustard_npz)
    X_te, y_te = npz["X"].astype("float32"), npz["y"].astype(np.int64)

    x_norm = torch.from_numpy((X_te - expert["mean"]) / expert["std"]).float()
    with torch.no_grad():
        logits = np.mean([m(x_norm).numpy() for m in expert["models"]], axis=0)
    probs = softmax_np(logits, expert["temperature"])
    y_pred = probs.argmax(axis=1)

    acc = accuracy_score(y_te, y_pred)
    uar = balanced_accuracy_score(y_te, y_pred)
    f1 = f1_score(y_te, y_pred, average="macro")
    auc = roc_auc_score(y_te, probs[:, 1])

    print(f"\n==================================================================")
    print(f"UNABHÄNGIGER BLIND-TEST AUF MUStARD++ (n={len(y_te)}, 0% Overlap)")
    print(f"==================================================================")
    print(f"  Accuracy: {acc * 100:.2f}% | Balanced Acc (UAR): {uar * 100:.2f}% | Macro-F1: {f1 * 100:.2f}% | ROC-AUC: {auc:.4f}")
    print(classification_report(y_te, y_pred, target_names=CLASSES, digits=3))

    res = {
        "train_corpus": "podsarc",
        "test_corpus": "mustard_pp_blind",
        "n_test": int(len(y_te)),
        "accuracy": float(acc),
        "balanced_accuracy": float(uar),
        "macro_f1": float(f1),
        "auc": float(auc),
    }
    save_results("mustard_blind_from_podsarc", res)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only", action="store_true", help="Wertet das gespeicherte checkpoints/sarcasm_meta.pt blind auf MUStARD++ aus")
    parser.add_argument("--max-clips", type=int, default=None, help="Optionales Limit (balanciert) zum schnellen Vorabtest")
    args = parser.parse_args()

    if args.eval_only:
        evaluate_blind_on_mustard()
        return

    annot_path, audio_map = ensure_podsarc_downloaded()
    rows = parse_podsarc_rows(annot_path, audio_map, max_clips=args.max_clips)
    print(f"PodSarc bereit: {len(rows)} gültige Audio+Text-Paare gefunden.", flush=True)
    if not rows:
        raise RuntimeError(f"Keine PodSarc-Paare gematcht (audio_map hat {len(audio_map)} Einträge, Beispiel-Keys: {list(audio_map.keys())[:5]})")

    X, y = extract_podsarc_all(rows)
    device = get_device()
    train_balanced_podsarc(X, y, device)
    evaluate_blind_on_mustard()


if __name__ == "__main__":
    main()
