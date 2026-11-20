"""Berechnet die Merkmale für das Text-Kontrarietäts-Modell (Widersprüche / Stimmungs-Brüche im Satz).

Wie erkennt man Unterschiede / Kontrarietät innerhalb eines Textes?
  Jeder Satz wird in Satzteil 1 (`part_1`) und Satzteil 2 (`part_2`) zerlegt.
  Mit `roberta-base` und unserem bereits trainierten Text-Stimmungsmodell (`checkpoints/text_emotion.pt`)
  berechnen wir für jeden Satz:
    1. `vec_full` (1536): `roberta-base`-Embedding des gesamten Satzes
    2. `vec_diff` (1536): `|vec_part1 - vec_part2|` (semantischer Unterschied zwischen Satzteil 1 und 2)
    3. `mood_contrast` (26): Explizite Stimmungs- und Valenz-Verläufe im Satz:
       - Stimmung (4) & Valenz (1) des gesamten Satzes
       - Stimmung (4) & Valenz (1) von Satzteil 1 (`part_1`)
       - Stimmung (4) & Valenz (1) von Satzteil 2 (`part_2`)
       - `|probs_1 - probs_2|` (4): Stimmungs-Sprung pro Gefühl zwischen Teil 1 und Teil 2
       - `val_1 - val_2`, `|val_1 - val_2|`, `val_1 * val_2` (3): Valenz-Bruch und Vorzeichenwechsel
       - `clash_pos_neg` (Teil 1 Freude × Teil 2 Wut/Trauer) & `clash_neg_pos` & `max_clash` (3)
       - Kosinus-Ähnlichkeit zwischen Satzteil 1 und Satzteil 2 (1)

Ergebnis: data/text_contrast_features.npy mit Form (Sätze, 3098), float16.

Aufruf: uv run features/extract_text_contrast.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CHECKPOINT_DIR = ROOT / "checkpoints"
sys.path.extend([str(ROOT / "models"), str(ROOT / "data_preprocessing")])

from build_text_contrast_csv import split_into_two_parts  # noqa: E402
from train_text import TextEmotionValenceNet, softmax_np  # noqa: E402

MODEL_NAME = "roberta-base"
BATCH_SIZE = 256


@torch.inference_mode()
def encode_batch(texts: list[str], tokenizer, model, device: str) -> np.ndarray:
    parts = []
    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc="roberta-base"):
        batch = texts[start : start + BATCH_SIZE]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
        out = model(**enc, output_hidden_states=True)
        cls_vec = out.hidden_states[-1][:, 0, :].float()
        last4 = torch.stack(out.hidden_states[-4:]).mean(dim=0).float()
        mask = enc.attention_mask.unsqueeze(-1).float()
        mean_pool = (last4 * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        vec = torch.cat([cls_vec, mean_pool], dim=1).cpu().numpy().astype("float16")
        parts.append(vec)
        if device == "mps" and (start // BATCH_SIZE) % 40 == 0:
            torch.mps.empty_cache()
    return np.concatenate(parts, axis=0)


@torch.inference_mode()
def evaluate_mood_ensemble(vecs: np.ndarray, ckpt: dict) -> tuple[np.ndarray, np.ndarray]:
    """Berechnet mit checkpoints/text_emotion.pt für jedes Embedding (N, 1536) -> (probs (N, 4), valence (N,))."""
    mean = np.asarray(ckpt["mean"], dtype="float32")
    std = np.asarray(ckpt["std"], dtype="float32")
    emotions = list(ckpt["emotions"])
    temp = float(ckpt.get("temperature", 1.0))

    heads = []
    for st in ckpt["states"]:
        m = TextEmotionValenceNet(len(mean), len(emotions))
        m.load_state_dict(st)
        m.eval()
        heads.append(m)

    n = len(vecs)
    all_logits = []
    all_val = []
    for start in range(0, n, 1024):
        x = torch.from_numpy((vecs[start : start + 1024].astype("float32") - mean) / std)
        l_batch = np.mean([h(x)[0].numpy() for h in heads], axis=0)
        v_batch = np.mean([h(x)[1].numpy() for h in heads], axis=0)
        all_logits.append(l_batch)
        all_val.append(v_batch)
    logits = np.concatenate(all_logits, axis=0)
    probs = softmax_np(logits, temp).astype("float32")
    valence = np.concatenate(all_val, axis=0).astype("float32")
    return probs, valence


def build_contrast_features(
    vec_full: np.ndarray,
    vec_p1: np.ndarray,
    vec_p2: np.ndarray,
    probs_full: np.ndarray,
    val_full: np.ndarray,
    probs_1: np.ndarray,
    val_1: np.ndarray,
    probs_2: np.ndarray,
    val_2: np.ndarray,
) -> np.ndarray:
    """Kombiniert Embeddings und Stimmungs-Sprung-Merkmale zu (N, 3098) in float16."""
    f1 = vec_p1.astype("float32")
    f2 = vec_p2.astype("float32")
    vec_diff = np.abs(f1 - f2).astype("float16")

    # Kosinus-Ähnlichkeit zwischen Satzteil 1 und Satzteil 2
    dot = (f1 * f2).sum(axis=1, keepdims=True)
    norm = (np.linalg.norm(f1, axis=1, keepdims=True) * np.linalg.norm(f2, axis=1, keepdims=True)) + 1e-6
    cos_sim = dot / norm

    probs_diff = np.abs(probs_1 - probs_2)
    val_diff = (val_1 - val_2)[:, None]
    abs_val_diff = np.abs(val_diff)
    val_prod = (val_1 * val_2)[:, None]

    # EMOTIONS = ["anger", "joy", "neutral", "sadness"] -> Index 1 = joy, Index 0 = anger, Index 3 = sadness
    pos_1, neg_1 = probs_1[:, 1:2], probs_1[:, 0:1] + probs_1[:, 3:4]
    pos_2, neg_2 = probs_2[:, 1:2], probs_2[:, 0:1] + probs_2[:, 3:4]
    clash_pos_neg = pos_1 * neg_2
    clash_neg_pos = neg_1 * pos_2
    max_clash = np.maximum(clash_pos_neg, clash_neg_pos)

    mood_feats = np.concatenate([
        probs_full, val_full[:, None],
        probs_1, val_1[:, None],
        probs_2, val_2[:, None],
        probs_diff,
        val_diff, abs_val_diff, val_prod,
        clash_pos_neg, clash_neg_pos, max_clash,
        cos_sim,
    ], axis=1).astype("float16")  # (N, 26)

    return np.concatenate([vec_full.astype("float16"), vec_diff, mood_feats], axis=1)


def main() -> None:
    df = pd.read_csv(DATA_DIR / "text_contrast.csv")
    texts = df["text"].fillna("").astype(str).tolist()
    p1_list, p2_list = [], []
    for _, r in df.iterrows():
        p1, p2 = str(r.get("part_1", "")), str(r.get("part_2", ""))
        if not p1 or not p2 or p1 == "nan" or p2 == "nan":
            p1, p2 = split_into_two_parts(str(r["text"]))
        p1_list.append(p1)
        p2_list.append(p2)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"{len(texts)} Sätze (jeweils Gesamtsatz + Satzteil 1 + Satzteil 2), Gerät: {device}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    vec_full = encode_batch(texts, tokenizer, model, device)
    vec_p1 = encode_batch(p1_list, tokenizer, model, device)
    vec_p2 = encode_batch(p2_list, tokenizer, model, device)

    text_ckpt = torch.load(CHECKPOINT_DIR / "text_emotion.pt", map_location="cpu", weights_only=False)
    probs_full, val_full = evaluate_mood_ensemble(vec_full, text_ckpt)
    probs_1, val_1 = evaluate_mood_ensemble(vec_p1, text_ckpt)
    probs_2, val_2 = evaluate_mood_ensemble(vec_p2, text_ckpt)

    features = build_contrast_features(
        vec_full, vec_p1, vec_p2,
        probs_full, val_full, probs_1, val_1, probs_2, val_2,
    )
    out_path = DATA_DIR / "text_contrast_features.npy"
    np.save(out_path, features)
    print(f"Gespeichert: {out_path} mit Form {features.shape}")


if __name__ == "__main__":
    main()
