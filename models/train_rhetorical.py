"""Trainiert Experte 4 als leichtgewichtiges MLP: Rhetorische-Fragen- & Skepsis-Detektor
(`checkpoints/text_rhetorical.pt`).

Klassen: ["normal", "rhetorical"]
Input:   Bereits berechneter roberta-base-Vektor (1536 Dim) + Fragezeichen-Flag (1 Dim) = 1537 Dim.
         (Kein zweiter Transformer-Lauf nötig!)
"""

import re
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

CLASSES = ["normal", "rhetorical"]

RHETORICAL_PATTERNS = [
    r"\bare you (kidding|joking|serious|out of your mind)\b",
    r"\bwhat could possibly go wrong\b",
    r"\bwho would have (thought|guessed)\b",
    r"\bwho (actually )?cares\b",
    r"\bwhy (on earth |the hell )?(would|do|did) (i|you|anyone)\b",
    r"\bdo i look like\b",
    r"\bwhat am i,?\s+(a|your)\b",
    r"\bisn'?t that (just )?(great|wonderful|lovely|amazing|nice|fantastic|neat)\b",
    r"\bseriously\?\s*$",
    r"\bdo you really expect me to\b",
    r"\bhow (stupid|dumb|naive) do you think\b",
    r"\boh really\??\b",
    r"\bwhy bother\b",
]

EXTRA_RHETORICAL_QUESTIONS = [
    "Are you kidding me right now?",
    "Are you seriously asking me that?",
    "What could possibly go wrong with this plan?",
    "Who would have ever guessed that would happen?",
    "Do I look like I was born yesterday?",
    "Do I look like I care about that?",
    "Isn't that just absolutely wonderful?",
    "Isn't this the best news you have heard all week?",
    "Why would anyone in their right mind do that?",
    "What am I, a mind reader?",
    "Do you really expect me to believe that story?",
    "Oh really, and I suppose you had nothing to do with it?",
    "Seriously, is that the best excuse you could come up with?",
    "Who cares what happens anyway?",
    "Why even bother trying at this point?",
    "Does it look like I'm having a good time?",
    "Can this day possibly get any better?",
    "How hard can it possibly be to follow simple instructions?",
    "What did you expect would happen when you ignored the warning?",
    "Did you actually think nobody would notice?",
    "Do cocaine smugglers write cocaine on the box?",
    "Is the Pope Catholic?",
    "Do bears live in the woods?",
    "Wait, you mean actions actually have consequences?",
    "Who knew that skipping sleep makes you tired?",
    "Oh, because that worked out so well last time, didn't it?",
    "Tell me again how great this idea is, won't you?",
    "Why don't we just set our money on fire while we're at it?",
    "Gee, how did you figure that out all by yourself?",
    "Wait, are you telling me gravity still works?",
    "Could you possibly walk any slower?",
    "Did you really need a PhD to figure that out?",
    "Have you ever considered thinking before speaking?",
    "And you're proud of that, are you?",
    "What gave it away, the sirens or the smoke?",
    "Was that supposed to be helpful?",
    "Do I have stupid written across my forehead?",
    "Really? You actually believe that nonsense?",
    "How on earth did you manage to mess that up?",
    "Why am I not surprised in the slightest?",
]

EXTRA_NORMAL_QUESTIONS = [
    "What time does the train leave tomorrow morning?",
    "Could you pass me the salt, please?",
    "Where did you put the keys to the car?",
    "How long does it take to get to the airport?",
    "Have you seen my glasses anywhere in the kitchen?",
    "Would you like coffee or tea with your breakfast?",
    "Can you help me carry these boxes upstairs?",
    "When is the deadline for the project report?",
    "Did you remember to lock the front door?",
    "What kind of music do you usually listen to?",
    "Are we still meeting at six o'clock tonight?",
    "How much did the repair end up costing?",
    "Which platform does the express bus depart from?",
    "Could you explain this formula to me one more time?",
    "Do you know if the library is open on Sundays?",
]


class RhetoricalMLP(nn.Module):
    """Kompaktes 3-Schicht-MLP (1537 -> 128 -> 32 -> 2)."""

    def __init__(self, in_dim: int = 1537, n_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(128, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.inference_mode()
def encode_roberta(texts: list[str], device: str) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained("roberta-base")
    enc = AutoModel.from_pretrained("roberta-base").to(device).eval()
    vecs = []
    bs = 64
    for i in range(0, len(texts), bs):
        batch = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
        out = enc(**batch).last_hidden_state
        cls_v = out[:, 0, :]
        mask = batch["attention_mask"].unsqueeze(-1).float()
        mean_v = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-5)
        vecs.append(torch.cat([cls_v, mean_v], dim=1).cpu().numpy())
    return np.concatenate(vecs, axis=0).astype("float32")


def add_q_flag(embs: np.ndarray, texts: list[str]) -> np.ndarray:
    q_flag = np.array([[1.0 if "?" in t else 0.0] for t in texts], dtype="float32")
    return np.concatenate([embs, q_flag], axis=1).astype("float32")


def train_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    device: str,
    seed: int,
) -> tuple[RhetoricalMLP, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    counts = np.bincount(y_tr, minlength=2).astype("float32")
    weights = torch.from_numpy(counts.sum() / (2 * np.maximum(counts, 1.0))).to(device)

    model = RhetoricalMLP(X_tr.shape[1], len(CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    crit = nn.CrossEntropyLoss(weight=weights)

    X_tr_t = torch.from_numpy(X_tr).float().to(device)
    y_tr_t = torch.from_numpy(y_tr).long().to(device)
    X_va_t = torch.from_numpy(X_va).float().to(device)

    best_f1 = -1.0
    best_state = None
    best_logits = None
    bs = 128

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
    df = pd.read_csv(DATA_DIR / "text_combined.csv")
    embs = np.load(DATA_DIR / "text_combined_roberta_clean.npy", mmap_mode="r")

    compiled = [re.compile(p, re.I) for p in RHETORICAL_PATTERNS]
    rhet_idx, norm_q_idx, norm_s_idx = [], [], []

    for i, (t, corp, emo) in enumerate(zip(df["text"].astype(str), df["corpus"].astype(str), df["emotion"].astype(str))):
        if len(t) < 10:
            continue
        is_q = "?" in t
        if is_q and any(rx.search(t) for rx in compiled):
            rhet_idx.append(i)
        elif is_q and corp == "dailydialog" and emo in ("neutral", "joy"):
            norm_q_idx.append(i)
        elif not is_q and emo in ("neutral", "joy"):
            norm_s_idx.append(i)

    rng = np.random.default_rng(SEED)
    sel_norm_q = rng.choice(norm_q_idx, size=min(600, len(norm_q_idx)), replace=False)
    sel_norm_s = rng.choice(norm_s_idx, size=min(400, len(norm_s_idx)), replace=False)
    sel_rhet = np.array(rhet_idx, dtype=int)

    extra_texts = EXTRA_RHETORICAL_QUESTIONS + EXTRA_NORMAL_QUESTIONS
    extra_y = np.array([1] * len(EXTRA_RHETORICAL_QUESTIONS) + [0] * len(EXTRA_NORMAL_QUESTIONS), dtype=np.int64)
    print(f"Extrahiere roberta-base für {len(extra_texts)} Zusatz-Fragen auf {device} …")
    X_extra = add_q_flag(encode_roberta(extra_texts, device), extra_texts)

    X_corp_rhet = add_q_flag(np.array(embs[sel_rhet], dtype="float32"), df["text"].iloc[sel_rhet].astype(str).tolist())
    X_corp_nq = add_q_flag(np.array(embs[sel_norm_q], dtype="float32"), df["text"].iloc[sel_norm_q].astype(str).tolist())
    X_corp_ns = add_q_flag(np.array(embs[sel_norm_s], dtype="float32"), df["text"].iloc[sel_norm_s].astype(str).tolist())

    X = np.concatenate([X_extra, X_corp_rhet, X_corp_nq, X_corp_ns], axis=0)
    y = np.concatenate([
        extra_y,
        np.ones(len(X_corp_rhet), dtype=np.int64),
        np.zeros(len(X_corp_nq), dtype=np.int64),
        np.zeros(len(X_corp_ns), dtype=np.int64),
    ])
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]

    print(f"Trainingsdaten Rhetorik-MLP: {len(X)} Sätze (rhetorical={int(y.sum())}, normal={int((y == 0).sum())})")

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

    out_path = CHECKPOINT_DIR / "text_rhetorical.pt"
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

    save_results("text_rhetorical", {
        "uar": float(uar),
        "auc": float(auc),
        "temperature": float(temperature),
        "n_samples": int(len(X)),
    })


if __name__ == "__main__":
    main()
