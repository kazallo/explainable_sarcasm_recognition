"""Trainiert das finale Sarkasmus-Meta-MLP (`checkpoints/sarcasm_meta.pt`) ausschließlich
auf den Outputs der 6 vorgelagerten ML-Experten-Modelle:
  1. Stimm-Emotions-MLP (4 Emo + 3 VAD)
  2. Text-Emotions- & Valenz-MLP (4 Emo + 1 Valenz)
  3. Text-Kontrast-MLP (Kontrast-Prob + Valenz-Sprung)
  4. Prosodie-Stil-MLP (Deadpan / Natural / Theatrical)
  5. Hyperbel-MLP (p_hyperbole)
  6. Inkongruenz-MLP (p_incongruent)
  + 3 Interaktions-Features (valence_gap, |valence_gap|, p_hyperbole * p_deadpan)
  = 22 kompakte Features -> Sarkasmus-MLP (22 -> 32 -> 16 -> 2).
"""

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_preprocessing"))
sys.path.insert(0, str(ROOT / "demos"))
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "features"))

from common import CHECKPOINT_DIR, DATA_DIR, SEED, get_device, save_results  # noqa: E402
from expert_llm_commonsense import analyze_commonsense_llm, analyze_commonsense_llm_batch  # noqa: E402
from extract_prosody import extract_prosody_contour  # noqa: E402
from train_best import calibrate_temperature, softmax_np  # noqa: E402
from train_hyperbole import HyperboleMLP  # noqa: E402
from train_prosody_style import ProsodyStyleMLP  # noqa: E402
from train_rhetorical import RhetoricalMLP  # noqa: E402

CLASSES = ["non_sarcasm", "sarcasm"]


class SarcasmMetaMLP(nn.Module):
    """Cross-Modal Fusion-MLP (33 Experten+Stimmverlauf + 1024 Audio + 1024 Text inkl. Audio×Text-Interaktion)."""

    def __init__(self, in_dim: int = 33, n_classes: int = 2) -> None:
        super().__init__()
        self.fusion = in_dim > 64
        if self.fusion:
            self.meta_dim = in_dim - 2048
            self.meta_branch = nn.Sequential(
                nn.Linear(self.meta_dim, 24),
                nn.LayerNorm(24),
                nn.GELU(),
                nn.Dropout(0.25),
            )
            self.audio_branch = nn.Sequential(
                nn.Linear(1024, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Dropout(0.55),
            )
            self.text_branch = nn.Sequential(
                nn.Linear(1024, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Dropout(0.55),
            )
            self.net = nn.Sequential(
                nn.Linear(24 + 32 * 4, 48),
                nn.LayerNorm(48),
                nn.GELU(),
                nn.Dropout(0.45),
                nn.Linear(48, n_classes),
            )
        else:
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fusion:
            m = self.meta_branch(x[:, : self.meta_dim])
            a = self.audio_branch(x[:, self.meta_dim : self.meta_dim + 1024])
            t = self.text_branch(x[:, self.meta_dim + 1024 :])
            h = torch.cat([m, a, t, a * t, t - a], dim=1)
            return self.net(h)
        return self.net(x)


def load_mlp_expert(path: Path, model_cls):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    models = []
    for state in ckpt["states"]:
        m = model_cls(ckpt["in_dim"], len(ckpt.get("classes") or ckpt.get("styles")))
        m.load_state_dict(state)
        m.eval()
        models.append(m)
    return {
        "models": models,
        "mean": np.asarray(ckpt["mean"], dtype="float32"),
        "std": np.asarray(ckpt["std"], dtype="float32"),
        "temperature": float(ckpt.get("temperature", 1.0)),
    }


def predict_mlp_expert(expert: dict, vec: np.ndarray) -> np.ndarray:
    x = torch.from_numpy((vec.astype("float32") - expert["mean"]) / expert["std"]).float().unsqueeze(0)
    with torch.no_grad():
        logits = np.mean([m(x).numpy() for m in expert["models"]], axis=0)
    return softmax_np(logits, expert["temperature"])[0]


def decode_audio_bytes(raw_bytes: bytes) -> np.ndarray:
    from audio import SAMPLE_RATE

    data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        import librosa
        data = librosa.resample(data, orig_sr=sr, target_sr=SAMPLE_RATE)
    return data.astype("float32")


def train_meta_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seed: int,
) -> tuple[SarcasmMetaMLP, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    counts = np.bincount(y_tr, minlength=2).astype("float32")
    weights = torch.from_numpy(counts.sum() / (2 * np.maximum(counts, 1.0)))

    model = SarcasmMetaMLP(X_tr.shape[1], 2)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)
    crit = nn.CrossEntropyLoss(weight=weights)

    X_tr_t = torch.from_numpy(X_tr).float()
    y_tr_t = torch.from_numpy(y_tr).long()
    X_va_t = torch.from_numpy(X_va).float()

    best_f1 = -1.0
    best_state = None
    best_logits = None

    for _ in range(80):
        model.train()
        opt.zero_grad()
        loss = crit(model(X_tr_t), y_tr_t)
        loss.backward()
        opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            logits = model(X_va_t).numpy()
        f1 = f1_score(y_va, logits.argmax(axis=1), average="macro")
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_logits = logits

    model.load_state_dict(best_state)
    model.eval()
    return model, best_logits


def _run_llm_column(X: np.ndarray, items: list[tuple[str, str | None]], partial_path: Path) -> np.ndarray:
    llm_scores = list(np.load(partial_path).tolist()) if partial_path.exists() else []
    if llm_scores:
        print(f"Setze fort ab Clip {len(llm_scores)}/{len(items)} aus {partial_path.name} …", flush=True)
    t_llm = time.perf_counter()
    chunk_size = 80
    while len(llm_scores) < len(items):
        start_i = len(llm_scores)
        chunk = items[start_i : start_i + chunk_size]
        chunk_scores = analyze_commonsense_llm_batch(chunk, batch_size=16)
        llm_scores.extend(chunk_scores)
        np.save(partial_path, np.asarray(llm_scores, dtype="float32"))
        print(f"  LLM Common-Sense: {len(llm_scores)}/{len(items)} Clips ({time.perf_counter() - t_llm:.1f} s)", flush=True)
    X[:, 18] = np.asarray(llm_scores, dtype="float32")
    if partial_path.exists():
        partial_path.unlink()
    return X


def main(use_full: bool = False, use_pp: bool = False) -> None:
    if use_pp:
        cache_llm_npz = DATA_DIR / "mustard_pp_meta_features_llm.npz"
        cache_npz = DATA_DIR / "mustard_pp_meta_features_base.npz"
        json_path = DATA_DIR / "mustard_pp_sarcasm.json"
        audio_dir = DATA_DIR / "mustard_pp_audio"
        partial_path = DATA_DIR / "mustard_pp_llm_scores_partial.npy"
    else:
        cache_llm_npz = DATA_DIR / "mustard_full_meta_features_llm.npz"
        cache_npz = DATA_DIR / "mustard_full_meta_features.npz"
        json_path = DATA_DIR / "mustard_sarcasm.json"
        audio_dir = DATA_DIR / "mustard_audio"
        partial_path = DATA_DIR / "mustard_llm_scores_partial.npy"

    if (use_full or use_pp) and cache_llm_npz.exists():
        print(f"Lade gecachte LLM-Meta-Features aus {cache_llm_npz} …")
        npz = np.load(cache_llm_npz)
        X, y = npz["X"].astype("float32"), npz["y"].astype(np.int64)
    elif (use_full or use_pp) and cache_npz.exists():
        print(f"Lade Basis-Meta-Features aus {cache_npz} und aktualisiere Common-Sense-Spalte per LLM …", flush=True)
        npz = np.load(cache_npz)
        X, y = npz["X"].astype("float32").copy(), npz["y"].astype(np.int64)
        with open(json_path) as f:
            meta = json.load(f)
        items = []
        for k, v in meta.items():
            if (audio_dir / f"{k}.wav").exists():
                ctx_arr = v.get("context", [])
                ctx_text = " ".join(str(c).strip() for c in ctx_arr[-2:] if str(c).strip()) if ctx_arr else None
                items.append((str(v["utterance"]).strip(), ctx_text))
        assert len(items) == len(X), f"Längen-Mismatch: {len(items)} vs {len(X)}"
        X = _run_llm_column(X, items, partial_path)
        np.savez(cache_llm_npz, X=X, y=y)
        print(f"Gecacht: {cache_llm_npz}")
    else:
        import audio_demo as demo  # Lazy-Import, damit kein zirkulärer Import entsteht
        from audio import SAMPLE_RATE, load_audio

        if use_full or use_pp:
            with open(json_path) as f:
                meta = json.load(f)
            rows = []
            for k, v in meta.items():
                wav_p = audio_dir / f"{k}.wav"
                if wav_p.exists():
                    rows.append({"id": k, "wav_path": wav_p, "utterance": v["utterance"], "context": v.get("context", []), "label": bool(v["sarcasm"])})
            ds_label = "MUStARD++" if use_pp else "MUStARD"
            print(f"Lade alle ML-Experten für {len(rows)} {ds_label}-Clips …", flush=True)
            # LLM wird im Anschluss per Batch berechnet (5-10x schneller als Einzelaufrufe)
            demo.analyze_commonsense_llm = lambda text, prev_text=None: {"clash_score": 0.0, "is_clash": False, "summary": ""}
        else:
            df = pd.read_parquet(DATA_DIR / "mustard_audio.parquet")
            rows = [
                {"id": Path(r["file"]).stem, "audio_bytes": r["audio"]["bytes"], "utterance": r["utterance"], "context": r["context"], "label": bool(r["label"])}
                for _, r in df.iterrows()
            ]
            print(f"Lade alle ML-Experten + LLM für {len(rows)} MUStARD-Clips …", flush=True)

        stem = "best_hubert_ms_wav2vec_ms_audeering_prosody_nomeld"
        bundle = demo.load_bundle(stem)
        needed = set(bundle["features"]) | {"hubert_ms", "wav2vec_ms", "audeering", "prosody"}
        tb = demo.get_text_bundle()

        prosody_exp = load_mlp_expert(CHECKPOINT_DIR / "prosody_style.pt", ProsodyStyleMLP)
        hyp_exp = load_mlp_expert(CHECKPOINT_DIR / "text_hyperbole.pt", HyperboleMLP)
        rhet_exp = load_mlp_expert(CHECKPOINT_DIR / "text_rhetorical.pt", RhetoricalMLP)

        t0 = time.perf_counter()
        features = []
        labels = []

        for idx, row in enumerate(rows):
            if "wav_path" in row:
                wave = load_audio(row["wav_path"])
            else:
                wave = decode_audio_bytes(row["audio_bytes"])
            if len(wave) < int(0.25 * SAMPLE_RATE):
                wave = np.pad(wave, (0, int(0.25 * SAMPLE_RATE) - len(wave)))

            feat_cache: dict[str, np.ndarray] = {}
            demo.extract_needed_features(wave, needed, feat_cache)

            v_probs = demo.predict_for_clip(bundle, feat_cache, [{"features": feat_cache}])
            v_vad = demo.extract_voice_vad(feat_cache, v_probs)

            pros = feat_cache["prosody"][0].astype("float32")
            p_in = np.concatenate([pros, feat_cache["audeering"][0, -3:].astype("float32")])
            ps_probs = predict_mlp_expert(prosody_exp, p_in)

            text = str(row["utterance"]).strip()
            t_res = demo.predict_text(text)

            tok = tb["tokenizer"]
            enc = tb["encoder"]
            dev = tb["device"]
            with torch.inference_mode():
                inp = tok([text], padding=True, return_tensors="pt", truncation=True, max_length=128).to(dev)
                out = enc(**inp).last_hidden_state
                mask = inp["attention_mask"].unsqueeze(-1).float()
                cls_v = out[:, 0, :]
                mean_v = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-5)
                r_vec = torch.cat([cls_v, mean_v], dim=1).cpu().numpy().astype("float32")[0]

            p_hyp = float(predict_mlp_expert(hyp_exp, r_vec)[1])
            p_inc = 0.0 if (use_full or use_pp) else float(analyze_commonsense_llm(text)["clash_score"])
            rhet_in = np.concatenate([r_vec, [1.0 if "?" in text else 0.0]]).astype("float32")
            p_rhet = float(predict_mlp_expert(rhet_exp, rhet_in)[1])

            c_prob = t_res["contrast"]["probs"].get("contrast", 0.0) if t_res.get("contrast") else 0.0
            v_jump = t_res["contrast"]["valence_jump"] if t_res.get("contrast") else 0.0
            gap = float(t_res["valence"] - v_vad["valence"])

            speaking_rate = float(pros[15])
            hnr_mean = float(pros[16])
            jitter = float(pros[18])
            shimmer = float(pros[19])
            contour = extract_prosody_contour(wave, pros)

            meta_vec = [
                v_probs["anger"], v_probs["joy"], v_probs["neutral"], v_probs["sadness"],
                v_vad["arousal"], v_vad["dominance"], v_vad["valence"],
                t_res["probs"]["anger"], t_res["probs"]["joy"], t_res["probs"]["neutral"], t_res["probs"]["sadness"],
                t_res["valence"],
                c_prob, v_jump,
                float(ps_probs[0]), float(ps_probs[1]), float(ps_probs[2]),
                p_hyp, p_inc, p_rhet,
                speaking_rate, hnr_mean, jitter, shimmer,
                gap, abs(gap), h_val_deadpan := p_hyp * float(ps_probs[0]),
                *[float(v) for v in contour],
            ]
            features.append(meta_vec)
            labels.append(int(row["label"]))

            if (idx + 1) % 100 == 0:
                print(f"  Verarbeitet: {idx + 1}/{len(rows)} Clips ({time.perf_counter() - t0:.1f} s)", flush=True)

        X = np.array(features, dtype="float32")
        y = np.array(labels, dtype="int64")
        print(f"Alle {len(rows)} Clips durch alle ML-Experten in {time.perf_counter() - t0:.1f} s. Matrix: {X.shape}", flush=True)
        if use_full or use_pp:
            np.savez(cache_npz, X=X, y=y)
            print(f"Basis-Features gecacht: {cache_npz}", flush=True)
            items = [
                (
                    str(r["utterance"]).strip(),
                    " ".join(str(c).strip() for c in r["context"][-2:] if str(c).strip()) if r["context"] else None,
                )
                for r in rows
            ]
            X = _run_llm_column(X, items, partial_path)
            np.savez(cache_llm_npz, X=X, y=y)
            print(f"Gecacht: {cache_llm_npz}")

    mean = X.mean(axis=0).astype("float32")
    std = np.maximum(X.std(axis=0), 1e-5).astype("float32")
    X_norm = (X - mean) / std

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_logits = np.zeros((len(X), 2), dtype="float32")
    states = []

    t_train = time.perf_counter()
    for fold, (tr, va) in enumerate(skf.split(X_norm, y)):
        m, logits = train_meta_fold(X_norm[tr], y[tr], X_norm[va], y[va], SEED + fold)
        oof_logits[va] = logits
        states.append(m.state_dict())

    temperature = calibrate_temperature(oof_logits, y)
    oof_probs = softmax_np(oof_logits, temperature)
    y_pred = oof_probs.argmax(axis=1)
    acc = accuracy_score(y, y_pred)
    f1 = f1_score(y, y_pred, average="macro")
    auc = roc_auc_score(y, oof_probs[:, 1])

    print(f"\nSarkasmus-Meta-MLP (Training: {(time.perf_counter() - t_train)*1000:.1f} ms):")
    print(f"  5-Fold CV Accuracy: {acc * 100:.2f}% | Macro-F1: {f1 * 100:.2f}% | ROC-AUC: {auc:.4f} (T={temperature:.2f})")
    print(classification_report(y, y_pred, target_names=CLASSES, digits=3))

    out_path = CHECKPOINT_DIR / "sarcasm_meta.pt"
    torch.save({
        "states": states,
        "mean": mean,
        "std": std,
        "classes": CLASSES,
        "in_dim": X.shape[1],
        "temperature": float(temperature),
        "accuracy": float(acc),
        "macro_f1": float(f1),
        "auc": float(auc),
    }, out_path)
    print(f"Gespeichert: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

    save_results("sarcasm_meta", {
        "accuracy": float(acc),
        "macro_f1": float(f1),
        "auc": float(auc),
        "temperature": float(temperature),
        "n_samples": int(len(X)),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Nutzt alle 690 MUStARD-WAVs aus data/mustard_audio/")
    parser.add_argument("--pp", action="store_true", help="Nutzt alle 1.201 MUStARD++-WAVs aus data/mustard_pp_audio/")
    args = parser.parse_args()
    main(use_full=args.full, use_pp=args.pp)
