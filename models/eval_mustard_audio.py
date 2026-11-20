"""Evaluiert die komplette Multi-Experten-Pipeline (Stimme + Text + Prosodie + Hyperbel + CommonSense)
auf den 200 Audio-Clips des MUStARD-Sarkasmus-Datensatzes (`data/mustard_audio.parquet`).

Misst:
  1. Zero-Shot-Ergebnis der aktuellen `analyze_discrepancy()`-Synthese (ohne Training auf MUStARD)
  2. 5-Fold Cross-Validation eines ultraleichten Meta-Klassifikators (Logistische Regression & 2-Layer-MLP)
     auf den kompakten Experten-Features.
"""

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "demos"))
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "features"))

import audio_demo as demo  # noqa: E402
from audio import SAMPLE_RATE  # noqa: E402
from expert_deadpan import analyze_prosody_style  # noqa: E402


def decode_audio_bytes(raw_bytes: bytes) -> np.ndarray:
    """Dekodiert WAV-Bytes zu 16-kHz-Mono float32."""
    data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        import librosa
        data = librosa.resample(data, orig_sr=sr, target_sr=SAMPLE_RATE)
    return data.astype("float32")


def main() -> None:
    parquet_path = ROOT / "data" / "mustard_audio.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"{parquet_path} nicht gefunden.")

    df = pd.read_parquet(parquet_path)
    print(f"Geladen: {len(df)} MUStARD-Clips (Sarkasmus={df['label'].sum()}, Nicht-Sarkasmus={(~df['label']).sum()})")

    # Single-Clip-Audio-Modell laden (ohne Sprecher-Normierung, da viele verschiedene Sprecher)
    stem = "best_hubert_ms_wav2vec_ms_audeering_prosody_nomeld"
    if not (ROOT / "checkpoints" / f"{stem}.pt").exists():
        stem = "best_hubert_ms_wav2vec_ms_audeering_prosody_nomeld_spknorm"
    print(f"Lade Stimm-Modell: {stem}")
    bundle = demo.load_bundle(stem)
    needed = set(bundle["features"]) | {"hubert_ms", "wav2vec_ms", "audeering", "prosody"}

    # Warmup für Text-Encoder
    demo.get_text_bundle()

    t0 = time.perf_counter()
    y_true = []
    zeroshot_probs = []
    meta_rows = []
    expert_hits = {"deadpan": [0, 0], "theatrical": [0, 0], "hyperbole": [0, 0], "commonsense": [0, 0], "text_contrast": [0, 0], "acoustic_clash": [0, 0]}

    for idx, row in df.iterrows():
        wave = decode_audio_bytes(row["audio"]["bytes"])
        if len(wave) < int(0.25 * SAMPLE_RATE):
            wave = np.pad(wave, (0, int(0.25 * SAMPLE_RATE) - len(wave)))

        feat_cache: dict[str, np.ndarray] = {}
        demo.extract_needed_features(wave, needed, feat_cache)

        probs = demo.predict_for_clip(bundle, feat_cache, [{"features": feat_cache}])
        top = max(probs, key=probs.get)
        vad = demo.extract_voice_vad(feat_cache, probs)
        prosody_style = analyze_prosody_style(feat_cache["prosody"])

        text = str(row["utterance"]).strip()
        text_res = demo.predict_text(text)
        disc = demo.analyze_discrepancy(top, probs, vad, text_res, prosody_style)

        is_sarc = int(bool(row["label"]))
        y_true.append(is_sarc)
        zeroshot_probs.append(disc["irony_prob"] / 100.0)

        for sig in disc["signals"]:
            if sig == "commonsense_clash":
                expert_hits["commonsense"][is_sarc] += 1
            elif sig in expert_hits:
                expert_hits[sig][is_sarc] += 1

        # 18 kompakte Experten-Features für den Meta-Klassifikator
        c_prob = text_res["contrast"]["probs"].get("contrast", 0.0) if text_res.get("contrast") else 0.0
        v_jump = text_res["contrast"]["valence_jump"] if text_res.get("contrast") else 0.0
        hyp_score = text_res["hyperbole"]["hyperbole_score"] if text_res.get("hyperbole") else 0.0
        cs_score = text_res["commonsense"]["clash_score"] if text_res.get("commonsense") else 0.0

        meta_vec = [
            probs.get("anger", 0.0),
            probs.get("joy", 0.0),
            probs.get("neutral", 0.0),
            probs.get("sadness", 0.0),
            vad["arousal"],
            vad["dominance"],
            vad["valence"],
            text_res["probs"].get("anger", 0.0),
            text_res["probs"].get("joy", 0.0),
            text_res["probs"].get("neutral", 0.0),
            text_res["probs"].get("sadness", 0.0),
            text_res["valence"],
            disc["valence_gap"],
            abs(disc["valence_gap"]),
            c_prob,
            v_jump,
            prosody_style["deadpan_score"],
            prosody_style["theatrical_score"],
            hyp_score,
            cs_score,
        ]
        meta_rows.append(meta_vec)

        if (idx + 1) % 50 == 0:
            print(f"  Verarbeitet: {idx + 1}/{len(df)} Clips ({time.perf_counter() - t0:.1f} s)")

    elapsed = time.perf_counter() - t0
    y = np.array(y_true, dtype=int)
    zs = np.array(zeroshot_probs, dtype=float)
    X = np.array(meta_rows, dtype=float)

    print("\n" + "=" * 65)
    print(f"FERTIG in {elapsed:.1f} s ({elapsed / len(df) * 1000:.1f} ms pro Clip inkl. HuBERT/Wav2Vec/RoBERTa)")
    print("=" * 65)

    print("\n1. Experten-Trefferquote (Nicht-Sarkasmus vs. Sarkasmus):")
    for k, (non_s, s) in expert_hits.items():
        print(f"   {k:16s}: {s:3d}x bei Sarkasmus  vs.  {non_s:3d}x bei Nicht-Sarkasmus")

    # Zero-Shot Bewertung (Schwellenwert 0.30 = medium, 0.50 = high)
    print("\n2. Zero-Shot Bewertung (aktuelle Demo-Heuristik ohne Training auf MUStARD):")
    print(f"   ROC-AUC: {roc_auc_score(y, zs):.3f}")
    for thresh in (0.20, 0.30, 0.40, 0.50):
        pred = (zs >= thresh).astype(int)
        acc = accuracy_score(y, pred)
        f1 = f1_score(y, pred, average="macro")
        print(f"   Schwelle >= {int(thresh*100):2d}% -> Acc: {acc*100:.1f}% | Macro-F1: {f1*100:.1f}%")

    # 3. 5-Fold CV mit leichtem Meta-Klassifikator auf den 20 Experten-Features
    print("\n3. Leichter Meta-Klassifikator (5-Fold Cross-Validation auf 20 Experten-Features):")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, clf_fn in [
        ("Logistische Regression", lambda: LogisticRegression(max_iter=1000, C=0.5)),
        ("Mini-MLP (20->32->1)", lambda: MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, alpha=1.0, random_state=42)),
    ]:
        oof_preds = np.zeros(len(y), dtype=float)
        t_cv = time.perf_counter()
        for tr, va in skf.split(X, y):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr])
            X_va = scaler.transform(X[va])
            clf = clf_fn()
            clf.fit(X_tr, y[tr])
            oof_preds[va] = clf.predict_proba(X_va)[:, 1]
        cv_ms = (time.perf_counter() - t_cv) * 1000
        pred_bin = (oof_preds >= 0.5).astype(int)
        print(
            f"   {name:24s} ({cv_ms:5.1f} ms für 5 Folds) -> "
            f"Acc: {accuracy_score(y, pred_bin)*100:.1f}% | "
            f"Macro-F1: {f1_score(y, pred_bin, average='macro')*100:.1f}% | "
            f"ROC-AUC: {roc_auc_score(y, oof_preds):.3f}"
        )


if __name__ == "__main__":
    main()
