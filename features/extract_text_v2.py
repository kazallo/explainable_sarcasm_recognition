"""Verbesserte Text-Embeddings aus roberta-base (v2: 3072 Dim pro Satz).

Kombiniert aus demselben einzigen roberta-base-Durchlauf:
  1. CLS-Vektor von Schicht -3 (Syntax / Negationen / Verneinungen)  -> 768
  2. CLS-Vektor der obersten Schicht -1 (Gesamtsemantik)             -> 768
  3. Mean-Pooling über die letzten 4 Schichten (Satz-Durchschnitt)   -> 768
  4. Max-Pooling über die letzten 4 Schichten (stärkstes Einzelwort) -> 768
  = 3072 Merkmale pro Satz in float16 (~650 MB).

Ergebnis: data/<datensatz>_roberta_v2.npy
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

MODEL_NAME = "roberta-base"
BATCH_SIZE = 128


def pool_roberta_v2(hidden_states: tuple[torch.Tensor, ...], attention_mask: torch.Tensor) -> torch.Tensor:
    """Baut den 3072-dim v2-Vektor direkt aus einem roberta-base Forward-Pass."""
    cls_mid = hidden_states[-3][:, 0, :].float()
    cls_top = hidden_states[-1][:, 0, :].float()
    last4 = torch.stack(hidden_states[-4:]).mean(dim=0).float()  # (B, T, 768)
    mask = attention_mask.unsqueeze(-1).float()  # (B, T, 1)
    mean_pool = (last4 * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    # Maske für Max-Pooling: Padding-Tokens auf -1e4 setzen
    masked_for_max = last4.masked_fill(mask == 0, -1e4)
    max_pool = masked_for_max.max(dim=1).values
    return torch.cat([cls_mid, cls_top, mean_pool, max_pool], dim=1)


@torch.inference_mode()
def encode_texts(texts: list[str], tokenizer, model, device: str) -> np.ndarray:
    parts = []
    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc="roberta-base v2"):
        batch = texts[start : start + BATCH_SIZE]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
        out = model(**enc, output_hidden_states=True)
        vec = pool_roberta_v2(out.hidden_states, enc.attention_mask).cpu().numpy().astype("float16")
        parts.append(vec)
        if device == "mps" and (start // BATCH_SIZE) % 50 == 0:
            torch.mps.empty_cache()
    return np.concatenate(parts, axis=0)


def main(dataset: str) -> None:
    table = pd.read_csv(DATA_DIR / f"{dataset}.csv")
    texts = table["text"].fillna("").astype(str).tolist()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"{len(texts)} Sätze aus {dataset}.csv, Modell: {MODEL_NAME} (v2: 3072 Dim), Gerät: {device}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    embeddings = encode_texts(texts, tokenizer, model, device)
    out_path = DATA_DIR / f"{dataset}_roberta_v2.npy"
    np.save(out_path, embeddings)
    print(f"Gespeichert: {out_path} mit Form {embeddings.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="text_combined")
    main(parser.parse_args().dataset)
