"""End-to-End Fine-Tuning von `roberta-base` auf data/text_combined.csv (4 Korpora).

Optimiert für Apple Silicon (`mps`) & CUDA:
  - Dynamic Padding pro Batch (spart ~50 % Rechenzeit bei kurzen Sätzen)
  - Mixed Precision (`fp16` autocast auf mps/cuda)
  - Differenzierte Lernraten: Encoder `2e-5`, Multi-Task-Kopf (Emotion + Valenz) `2e-4`
  - Ausgewogenes Sampling über alle (Korpus, Emotion)-Gruppen via WeightedRandomSampler
  - Temperatur-Kalibrierung auf dem Validierungs-Split

Ergebnis: checkpoints/text_emotion_ft/ (Encoder + Multi-Task-Kopf) und results/text_emotion_ft.json
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, mean_absolute_error, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from common import CHECKPOINT_DIR, DATA_DIR, EMOTIONS, SEED, get_device, per_corpus_uar, save_results
from train_text import calibrate_temperature, softmax_np

MODEL_NAME = "roberta-base"
MAX_LEN = 80
BATCH_SIZE = 64


class TextDataset(Dataset):
    def __init__(self, encodings: list[dict], labels: np.ndarray, valences: np.ndarray) -> None:
        self.encodings = encodings
        self.labels = labels
        self.valences = valences

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = dict(self.encodings[idx])
        item["label"] = int(self.labels[idx])
        item["valence"] = float(self.valences[idx])
        return item


def make_collate_fn(pad_id: int):
    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        max_l = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        attn_mask = []
        labels = []
        valences = []
        for x in batch:
            pad_n = max_l - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad_n)
            attn_mask.append(x["attention_mask"] + [0] * pad_n)
            labels.append(x["label"])
            valences.append(x["valence"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "valences": torch.tensor(valences, dtype=torch.float32),
        }

    return collate


class RobertaEmotionValenceModel(nn.Module):
    """End-to-End roberta-base + Multi-Task-Kopf (4 Emotionen + Valenz -1..+1)."""

    def __init__(self, model_name: str = MODEL_NAME, n_classes: int = 4) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, attn_implementation="eager")
        hidden = self.encoder.config.hidden_size  # 768
        self.head_trunk = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Dropout(0.20),
            nn.Linear(hidden * 2, 256),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.emotion_head = nn.Linear(256, n_classes)
        self.valence_head = nn.Linear(256, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cls_vec = out[:, 0, :]
        mask = attention_mask.unsqueeze(-1).float()
        mean_vec = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        h = self.head_trunk(torch.cat([cls_vec, mean_vec], dim=1))
        return self.emotion_head(h), torch.tanh(self.valence_head(h)).squeeze(-1)


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits, all_vals = [], []
    use_amp = device == "cuda"
    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        if use_amp:
            with torch.autocast(device_type=device, dtype=torch.float16):
                logits, val = model(ids, mask)
        else:
            logits, val = model(ids, mask)
        all_logits.append(logits.float().cpu().numpy())
        all_vals.append(val.float().cpu().numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_vals, axis=0)


def main(
    dataset: str,
    epochs: int,
    model_name: str = MODEL_NAME,
    batch_size: int = BATCH_SIZE,
    freeze_layers: int | None = None,
) -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    table = pd.read_csv(DATA_DIR / f"{dataset}.csv")
    usable = table["emotion"].isin(EMOTIONS).to_numpy()
    masks = {s: usable & (table["split"] == s).to_numpy() for s in ("train", "val", "test")}

    print(f"Tokenisiere {int(usable.sum())} Sätze mit {model_name} (max_len={MAX_LEN}) …", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    texts = table["text"].fillna("").astype(str).tolist()
    enc_all = tokenizer(texts, truncation=True, max_length=MAX_LEN, padding=False)
    all_encodings = [
        {"input_ids": enc_all["input_ids"][i], "attention_mask": enc_all["attention_mask"][i]}
        for i in range(len(texts))
    ]

    labels = np.array([EMOTIONS.index(e) if e in EMOTIONS else -1 for e in table["emotion"]], dtype=np.int64)
    valences = table["valence"].to_numpy(dtype=np.float32)

    # Ausgewogenes Sampling über (Korpus, Emotion)
    tr_idx = np.where(masks["train"])[0]
    va_idx = np.where(masks["val"])[0]
    te_idx = np.where(masks["test"])[0]

    groups = (table["corpus"] + "_" + table["emotion"]).to_numpy()[tr_idx]
    _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    sample_w = (1.0 / cnt)[inv]
    sampler = WeightedRandomSampler(weights=sample_w, num_samples=len(tr_idx), replacement=True)

    collate_fn = make_collate_fn(tokenizer.pad_token_id)
    ds_tr = TextDataset([all_encodings[i] for i in tr_idx], labels[tr_idx], valences[tr_idx])
    ds_va = TextDataset([all_encodings[i] for i in va_idx], labels[va_idx], valences[va_idx])
    ds_te = TextDataset([all_encodings[i] for i in te_idx], labels[te_idx], valences[te_idx])

    dl_tr = DataLoader(ds_tr, batch_size=batch_size, sampler=sampler, collate_fn=collate_fn)
    dl_va = DataLoader(ds_va, batch_size=128, shuffle=False, collate_fn=collate_fn)
    dl_te = DataLoader(ds_te, batch_size=128, shuffle=False, collate_fn=collate_fn)

    device = get_device()
    print(f"Starte End-to-End Fine-Tuning ({model_name}) auf {device} ({epochs} Epochen, bs={batch_size}, {len(ds_tr)} Train / {len(ds_va)} Val / {len(ds_te)} Test)", flush=True)

    model = RobertaEmotionValenceModel(model_name, len(EMOTIONS)).to(device)
    # Untere Transformer-Schichten + Embeddings einfrieren -> schneller & weniger Overfitting
    for p in model.encoder.embeddings.parameters():
        p.requires_grad = False
    n_freeze = freeze_layers if freeze_layers is not None else (len(model.encoder.encoder.layer) // 2)
    for layer in model.encoder.encoder.layer[:n_freeze]:
        for p in layer.parameters():
            p.requires_grad = False

    opt = torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": 3e-5},
        {"params": model.head_trunk.parameters(), "lr": 2e-4},
        {"params": model.emotion_head.parameters(), "lr": 2e-4},
        {"params": model.valence_head.parameters(), "lr": 2e-4},
    ], weight_decay=0.01)

    total_steps = len(dl_tr) * epochs
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.08 * total_steps), num_training_steps=total_steps)
    ce_loss = nn.CrossEntropyLoss(label_smoothing=0.05)
    mse_loss = nn.SmoothL1Loss()

    out_dir = CHECKPOINT_DIR / "text_emotion_ft"
    out_dir.mkdir(parents=True, exist_ok=True)

    best_score = -1.0
    best_val_logits = None
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

    y_va = labels[va_idx]
    y_te = labels[te_idx]
    v_te = valences[te_idx]

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        running_loss = 0.0
        for step, batch in enumerate(dl_tr, 1):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            yb = batch["labels"].to(device)
            vb = batch["valences"].to(device)

            opt.zero_grad()
            if use_amp:
                with torch.autocast(device_type=device, dtype=torch.float16):
                    logits, pred_v = model(ids, mask)
                    loss = ce_loss(logits, yb) + 0.3 * mse_loss(pred_v, vb)
            else:
                logits, pred_v = model(ids, mask)
                loss = ce_loss(logits, yb) + 0.3 * mse_loss(pred_v, vb)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            running_loss += float(loss.item())

            if step == 1 or step % 100 == 0:
                print(f"  Epoche {ep}/{epochs} | Schritt {step}/{len(dl_tr)} | Loss: {running_loss / step:.4f} ({time.perf_counter() - ep_t0:.0f} s)", flush=True)

        val_logits, _ = evaluate(model, dl_va, device)
        val_uars = per_corpus_uar(table, masks["val"], y_va, val_logits.argmax(1))
        val_mean = float(np.mean(list(val_uars.values())))
        print(f"Epoche {ep} fertig in {time.perf_counter() - ep_t0:.0f} s | Val Korpus-UAR: {val_mean:.1%} ({val_uars})", flush=True)

        if val_mean > best_score:
            best_score = val_mean
            best_val_logits = val_logits
            model.encoder.save_pretrained(out_dir / "encoder")
            tokenizer.save_pretrained(out_dir / "encoder")
            torch.save({
                "head_trunk": model.head_trunk.state_dict(),
                "emotion_head": model.emotion_head.state_dict(),
                "valence_head": model.valence_head.state_dict(),
                "emotions": EMOTIONS,
            }, out_dir / "heads.pt")

    # Bestes Modell auf Testset laden & kalibrieren
    best_model = RobertaEmotionValenceModel(str(out_dir / "encoder"), len(EMOTIONS)).to(device)
    heads_ckpt = torch.load(out_dir / "heads.pt", map_location=device, weights_only=False)
    best_model.head_trunk.load_state_dict(heads_ckpt["head_trunk"])
    best_model.emotion_head.load_state_dict(heads_ckpt["emotion_head"])
    best_model.valence_head.load_state_dict(heads_ckpt["valence_head"])

    temperature = calibrate_temperature(best_val_logits, y_va)
    heads_ckpt["temperature"] = float(temperature)
    torch.save(heads_ckpt, out_dir / "heads.pt")

    test_logits, test_vals = evaluate(best_model, dl_te, device)
    proba_test = softmax_np(test_logits, temperature)
    pred = proba_test.argmax(1)

    test_uar = float(recall_score(y_te, pred, average="macro"))
    by_corpus = per_corpus_uar(table, masks["test"], y_te, pred)
    recalls = recall_score(y_te, pred, average=None)
    valence_mae = float(mean_absolute_error(v_te, test_vals))

    print(f"\n=== FERTIG nach {(time.perf_counter() - t0) / 60:.1f} Min. (T={temperature:.2f}) ===")
    print(f"Test: UAR gesamt {test_uar:.1%}, Mittel der Korpora {np.mean(list(by_corpus.values())):.1%}")
    print(f"Valenz-MAE (Skala -1..+1): {valence_mae:.3f}")
    print("  pro Korpus: " + ", ".join(f"{c} {v:.1%}" for c, v in by_corpus.items()))
    for e, r in zip(EMOTIONS, recalls):
        print(f"  {e:<8} {r:.1%}")

    print("\nVerwechslungsmatrix (Zeile = richtig, Spalte = vorhergesagt):")
    print(f"{'':<9}" + "".join(f"{e:>9}" for e in EMOTIONS))
    for e, row in zip(EMOTIONS, confusion_matrix(y_te, pred)):
        print(f"{e:<9}" + "".join(f"{n:>9}" for n in row))

    save_results("text_emotion_ft", {
        "dataset": dataset,
        "backbone": f"{model_name}-finetuned",
        "epochs": epochs,
        "batch_size": batch_size,
        "temperature": float(temperature),
        "test_uar": test_uar,
        "test_uar_per_corpus": by_corpus,
        "valence_mae": valence_mae,
        "recall": dict(zip(EMOTIONS, map(float, recalls))),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="text_combined")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--model", type=str, default=MODEL_NAME, help="HuggingFace-Backbone, z. B. roberta-large oder microsoft/deberta-v3-large")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--freeze-layers", type=int, default=None)
    args = parser.parse_args()
    bs = args.batch_size if args.batch_size is not None else (32 if "large" in args.model.lower() else BATCH_SIZE)
    main(args.dataset, args.epochs, model_name=args.model, batch_size=bs, freeze_layers=args.freeze_layers)
