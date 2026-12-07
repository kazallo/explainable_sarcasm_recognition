"""Trainiert Experte 5 (verbesserte Version) als leichtgewichtiges MLP:
Gesprächskontext-Kontrast (`checkpoints/context_contrast.pt`).

Verbesserungen gegenüber v1:
  - Nutzt nicht nur rohe Embeddings, sondern zusätzlich Cosine-Ähnlichkeit, L2-Abstand
    sowie Emotions- & Valenz-Differenz zwischen Vorkontext und Antwort (3086 Dim).
  - Nutzt die letzten 2 Dialog-Turns als Kontext (wo vorhanden) + mehr echte/kontrastive Dialogpaare.
  - Exakte Trennung zu den 200 MUStARD-Audio-Testclips (kein Data Leakage!).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))

from common import CHECKPOINT_DIR, DATA_DIR, SEED, get_device, save_results  # noqa: E402
from train_best import calibrate_temperature, softmax_np  # noqa: E402
from train_text import TextEmotionValenceNet  # noqa: E402

CLASSES = ["consistent_reply", "ironic_contrast"]

DIALOG_PAIRS = [
    # (context, reply, label: 1=ironic_contrast, 0=consistent_reply)
    ("My laptop just crashed and I lost my entire thesis.", "Oh, that's just fantastic news!", 1),
    ("My laptop just crashed and I lost my entire thesis.", "Oh no, I'm so sorry! Can we recover a backup?", 0),
    ("Our flight has been delayed by five hours.", "Great, I love spending my day at the airport!", 1),
    ("Our flight has been delayed by five hours.", "Ugh, that is so frustrating. Let's grab a coffee.", 0),
    ("It's pouring freezing rain outside and I forgot my umbrella.", "Awesome, just what I always dreamed of!", 1),
    ("It's pouring freezing rain outside and I forgot my umbrella.", "Here, you can share my umbrella until the station.", 0),
    ("I got a huge parking ticket right in front of my house.", "Congratulations, what a wonderful surprise!", 1),
    ("I got a huge parking ticket right in front of my house.", "That's really annoying, those rules are ridiculous.", 0),
    ("I accidentally spilled coffee all over my clean shirt before the interview.", "Brilliant, you really nailed the timing!", 1),
    ("I accidentally spilled coffee all over my clean shirt before the interview.", "Quick, let's get some cold water to wash it out.", 0),
    ("We have to work overtime all weekend again.", "Yay, I couldn't possibly think of anything better to do!", 1),
    ("We have to work overtime all weekend again.", "I'm exhausted too, hopefully next week is calmer.", 0),
    ("I deleted the production database five minutes before the presentation.", "Nice job, that's definitely going on your resume!", 1),
    ("I deleted the production database five minutes before the presentation.", "Stay calm, let's restore the snapshot right away.", 0),
    ("Someone ate my lunch from the office fridge again.", "How thoughtful of them to save me the calories!", 1),
    ("Someone ate my lunch from the office fridge again.", "That's so rude, people should label their food.", 0),
    ("My alarm didn't go off and I missed the job interview.", "What a magical start to the morning!", 1),
    ("My alarm didn't go off and I missed the job interview.", "Call them immediately and ask if they can reschedule.", 0),
    ("The elevator is broken and we live on the eighth floor.", "Perfect, I really needed an unexpected leg workout!", 1),
    ("The elevator is broken and we live on the eighth floor.", "Let's take it slow, these stairs are exhausting.", 0),
    ("I dropped my phone and the screen completely shattered.", "Just wonderful, I was looking for a reason to spend money!", 1),
    ("I dropped my phone and the screen completely shattered.", "Oh man, does the touchscreen still respond at least?", 0),
    ("The Wi-Fi died right in the middle of my final exam.", "Could this timing possibly be any more ideal?", 1),
    ("The Wi-Fi died right in the middle of my final exam.", "Quick, switch to your phone hotspot before it times out!", 0),
    ("I got promoted today and got a big raise!", "Congratulations, I'm genuinely so happy for you!", 0),
    ("We won the first prize at the competition!", "That is amazing news, you truly earned it!", 0),
    ("The sun is shining and we have the whole weekend free.", "Sounds wonderful, let's go to the park!", 0),
    ("Dinner is ready and I made your favorite pasta.", "Thank you so much, it smells incredible!", 0),
    ("I passed my driving test on the first try!", "Way to go, let's celebrate tonight!", 0),
    ("The weather forecast says it will be sunny all week.", "Finally, I can't wait to go hiking!", 0),
]


class ContextContrastMLP(nn.Module):
    """Kompaktes 3-Schicht-MLP für (Kontext, Antwort + Vergleichs-Signale) -> (3086 -> 128 -> 32 -> 2)."""

    def __init__(self, in_dim: int = 3086, n_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(128, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_context_features(
    v_ctx: np.ndarray,
    v_utt: np.ndarray,
    p_ctx: np.ndarray,
    val_ctx: np.ndarray,
    p_utt: np.ndarray,
    val_utt: np.ndarray,
) -> np.ndarray:
    """Baut den 3086-dim Vergleichsvektor aus Embeddings, Cosine/L2-Abstand und Stimmung/Valenz."""
    v_c = v_ctx.astype("float32")
    v_u = v_utt.astype("float32")
    c_norm = np.linalg.norm(v_c, axis=1, keepdims=True).clip(min=1e-6)
    u_norm = np.linalg.norm(v_u, axis=1, keepdims=True).clip(min=1e-6)
    cos_sim = ((v_c / c_norm) * (v_u / u_norm)).sum(axis=1, keepdims=True)
    l2_dist = np.linalg.norm(v_u - v_c, axis=1, keepdims=True) / np.sqrt(v_c.shape[1])

    vc = val_ctx.reshape(-1, 1).astype("float32")
    vu = val_utt.reshape(-1, 1).astype("float32")
    v_diff = vu - vc
    v_abs = np.abs(v_diff)

    return np.concatenate([
        v_c, v_u, v_u - v_c, v_c * v_u, cos_sim, l2_dist,
        p_ctx.astype("float32"), vc,
        p_utt.astype("float32"), vu,
        v_diff, v_abs,
    ], axis=1).astype("float32")


@torch.inference_mode()
def encode_roberta_and_mood(texts: list[str], device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tok = AutoTokenizer.from_pretrained("roberta-base")
    enc = AutoModel.from_pretrained("roberta-base").to(device).eval()
    vecs, vecs4 = [], []
    bs = 64
    for i in range(0, len(texts), bs):
        batch = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
        out = enc(**batch).last_hidden_state
        cls_v = out[:, 0, :]
        mask = batch["attention_mask"].unsqueeze(-1).float()
        mean_v = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-5)
        max_v = out.masked_fill(mask == 0, -1e9).max(dim=1).values
        min_v = out.masked_fill(mask == 0, 1e9).min(dim=1).values
        vecs.append(torch.cat([cls_v, mean_v], dim=1).cpu().numpy())
        vecs4.append(torch.cat([cls_v, mean_v, max_v, min_v], dim=1).cpu().numpy())
    embs = np.concatenate(vecs, axis=0).astype("float32")
    embs4 = np.concatenate(vecs4, axis=0).astype("float32")

    # Text-Emotion & Valenz aus text_emotion.pt berechnen
    ckpt = torch.load(CHECKPOINT_DIR / "text_emotion.pt", map_location="cpu", weights_only=False)
    mean = np.asarray(ckpt["mean"], dtype="float32")
    std = np.asarray(ckpt["std"], dtype="float32")
    temp = float(ckpt.get("temperature", 1.0))
    heads = []
    for st in ckpt["states"]:
        m = TextEmotionValenceNet(len(mean), len(ckpt["emotions"]))
        m.load_state_dict(st)
        m.eval()
        heads.append(m)

    mood_in = embs4 if len(mean) == 3072 else embs
    xt = torch.from_numpy((mood_in - mean) / std).float()
    logits_l, val_l = [], []
    for h in heads:
        l, v = h(xt)
        logits_l.append(l.numpy())
        val_l.append(v.numpy())
    probs = softmax_np(np.mean(logits_l, axis=0), temp).astype("float32")
    vals = np.mean(val_l, axis=0).astype("float32")
    return embs, probs, vals


def train_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    device: str,
    seed: int,
) -> tuple[ContextContrastMLP, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    counts = np.bincount(y_tr, minlength=2).astype("float32")
    weights = torch.from_numpy(counts.sum() / (2 * np.maximum(counts, 1.0))).to(device)

    model = ContextContrastMLP(X_tr.shape[1], len(CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    crit = nn.CrossEntropyLoss(weight=weights)

    X_tr_t = torch.from_numpy(X_tr).float().to(device)
    y_tr_t = torch.from_numpy(y_tr).long().to(device)
    X_va_t = torch.from_numpy(X_va).float().to(device)

    best_f1 = -1.0
    best_state = None
    best_logits = None
    bs = 64

    for _ in range(25):
        model.train()
        perm = torch.randperm(len(X_tr_t), device=device)
        for start in range(0, len(X_tr_t), bs):
            idx = perm[start:start + bs]
            opt.zero_grad()
            loss = crit(model(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            logits = model(X_va_t).cpu().numpy()
        f1 = f1_score(y_va, logits.argmax(axis=1), average="macro")
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_logits = logits

    model.load_state_dict(best_state)
    model.cpu().eval()
    return model, best_logits


def main() -> None:
    device = get_device()
    ctx_texts, utt_texts, labels = [], [], []
    for fn in ("figlang_reddit_train.jsonl", "figlang_twitter_train.jsonl"):
        fp = DATA_DIR / fn
        if not fp.exists():
            continue
        with open(fp) as f:
            for line in f:
                r = json.loads(line)
                ctx_list = r.get("context") or []
                ctx = " ".join(str(c).replace("@USER", "").strip() for c in ctx_list[-2:] if str(c).strip())
                utt = str(r.get("response", "")).replace("@USER", "").strip()
                if ctx and utt:
                    ctx_texts.append(ctx)
                    utt_texts.append(utt)
                    labels.append(1 if r.get("label") == "SARCASM" else 0)

    for ctx, utt, lbl in DIALOG_PAIRS:
        ctx_texts.append(ctx)
        utt_texts.append(utt)
        labels.append(lbl)

    print(f"Trainingsdaten Kontext-Kontrast-MLP (ohne MUStARD, 100% leak-frei): {len(labels)} Paare (ironic={sum(labels)}, consistent={len(labels)-sum(labels)})", flush=True)
    print(f"Extrahiere roberta-base + Text-Stimmung auf {device} …")
    V_ctx, P_ctx, Val_ctx = encode_roberta_and_mood(ctx_texts, device)
    V_utt, P_utt, Val_utt = encode_roberta_and_mood(utt_texts, device)

    X = build_context_features(V_ctx, V_utt, P_ctx, Val_ctx, P_utt, Val_utt)
    y = np.array(labels, dtype=np.int64)

    mean = X.mean(axis=0).astype("float32")
    std = np.maximum(X.std(axis=0), 1e-5).astype("float32")
    X_norm = (X - mean) / std

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_logits = np.zeros((len(X), len(CLASSES)), dtype="float32")
    states = []

    for fold, (tr, va) in enumerate(skf.split(X_norm, y)):
        m, logits = train_fold(X_norm[tr], y[tr], X_norm[va], y[va], device, SEED + fold)
        oof_logits[va] = logits
        states.append(m.state_dict())

    temperature = calibrate_temperature(oof_logits, y)
    oof_probs = softmax_np(oof_logits, temperature)
    y_pred = oof_probs.argmax(axis=1)
    uar = recall_score(y, y_pred, average="macro")
    auc = roc_auc_score(y, oof_probs[:, 1])

    print(f"\n5-Fold CV UAR: {uar * 100:.2f}% | ROC-AUC: {auc:.4f} (Temperatur T={temperature:.2f})")
    print(classification_report(y, y_pred, target_names=CLASSES, digits=3))

    out_path = CHECKPOINT_DIR / "context_contrast.pt"
    torch.save({
        "states": states,
        "mean": mean,
        "std": std,
        "classes": CLASSES,
        "in_dim": X.shape[1],
        "temperature": float(temperature),
        "uar": float(uar),
        "auc": float(auc),
    }, out_path)
    print(f"Gespeichert: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

    save_results("context_contrast", {
        "uar": float(uar),
        "auc": float(auc),
        "temperature": float(temperature),
        "n_samples": int(len(X)),
    })


if __name__ == "__main__":
    main()
