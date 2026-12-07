"""Säule 1: Dediziertes Text-Sarkasmus-Modell (End-to-End Fine-Tuning auf ~20.300 Sarkasmus-Sätzen).

Trainiert auf:
  - FigLang2020 (Reddit + Twitter, ~9.400 Sätze, 0 % Overlap)
  - PodSarc Train (27 komplette Episoden 51..77, n=9.998; Episoden 78–80 streng ausgeschlossen!)
  - MUStARD++ Train (80 % komplette TV-Episoden-Blöcke, n=941; 20 % Test-Blöcke streng ausgeschlossen!)

Erzeugt:
  - data/text_sarcasm_oof_and_test.npz (~60 KB: leak-freie 5-Fold-OOF & Blind-Test-Wahrscheinlichkeiten für die 3-Säulen-Fusion)
  - checkpoints/text_sarcasm_ft/ (kompaktes Produktiv-Modell für die Live-Demo + Wort-Highlighting)
  - results/text_sarcasm_ft.json (Text-Only Ablations-Baseline)

Aufruf auf dem GPU-Server:
  nohup python models/train_text_sarcasm.py > text_sarcasm.log 2>&1 &
  tail -f text_sarcasm.log
"""

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
for sub in ("data_preprocessing", "Data_Preprocessing", "models", "features"):
    sys.path.insert(0, str(ROOT / sub))

from common import CHECKPOINT_DIR, DATA_DIR, SEED, get_device, save_results  # noqa: E402
from train_best import calibrate_temperature, softmax_np  # noqa: E402
from train_multidomain_sarcasm import PODSARC_TEST_EPISODES, eval_split, mustard_episode_group  # noqa: E402

FIGLANG_URLS = {
    "figlang_reddit_train.jsonl": "https://huggingface.co/datasets/tasksource/figlang2020-sarcasm/resolve/main/sarcasm_detection_shared_task_reddit_training.jsonl",
    "figlang_twitter_train.jsonl": "https://huggingface.co/datasets/tasksource/figlang2020-sarcasm/resolve/main/sarcasm_detection_shared_task_twitter_training.jsonl",
}
MUSTARD_PP_CSV_URL = "https://raw.githubusercontent.com/cfiltnlp/MUStARD_Plus_Plus/main/mustard++_text.csv"
PODSARC_ANNOT_ID = "1rOSU0YhINRQQdUEFYibq6hC0H41a0PqH"


def ensure_text_datasets() -> tuple[list[tuple[str, int]], list[str], np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. FigLang2020 (Reddit + Twitter)
    figlang_pairs: list[tuple[str, int]] = []
    for fname, url in FIGLANG_URLS.items():
        fp = DATA_DIR / fname
        if not fp.exists():
            print(f"Lade {fname} herunter …", flush=True)
            urllib.request.urlretrieve(url, fp)
        with open(fp) as f:
            for line in f:
                r = json.loads(line)
                txt = str(r.get("response", "")).replace("@USER", "").strip()
                if txt:
                    figlang_pairs.append((txt, 1 if r.get("label") == "SARCASM" else 0))

    # 2. PodSarc Annotationen
    pod_path = DATA_DIR / "podsarc_annotations.json"
    if not pod_path.exists() or pod_path.stat().st_size < 10_000:
        try:
            import gdown
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
            import gdown
        print("Lade PodSarc-Annotationen herunter …", flush=True)
        gdown.download(id=PODSARC_ANNOT_ID, output=str(pod_path), quiet=False)

    with open(pod_path) as f:
        pod_raw = [r for r in json.load(f) if str(r.get("text", "")).strip()]
    pod_texts = [str(r["text"]).strip() for r in pod_raw]
    pod_eps = np.array([str(r["nid"]).split("_")[0] for r in pod_raw])
    pod_y = np.array([
        (1 if r.get("human_check") == "sarcasm" else 0)
        if r.get("human_check") in ("sarcasm", "non-sarcasm")
        else (1 if r.get("gpt4o_sarcasm") else 0)
        for r in pod_raw
    ], dtype=np.int64)

    # 3. MUStARD++ Text-Daten (exakt dieselben 1.201 *_u Zeilen in identischer Reihenfolge!)
    mus_json = DATA_DIR / "mustard_pp_sarcasm.json"
    if mus_json.exists():
        with open(mus_json) as f:
            mus_meta = json.load(f)
        mus_items = [(k, v) for k, v in mus_meta.items() if k.endswith("_u")]
    else:
        csv_path = DATA_DIR / "mustard_pp_text.csv"
        if not csv_path.exists():
            print("Lade MUStARD++ CSV herunter …", flush=True)
            urllib.request.urlretrieve(MUSTARD_PP_CSV_URL, csv_path)
        df = pd.read_csv(csv_path)
        mus_items = []
        for _, row in df[df["Sarcasm"].notna()].iterrows():
            k = str(row["KEY"]).strip()
            if not k.endswith("_u"):
                continue
            mus_items.append((k, {
                "utterance": str(row["SENTENCE"]).strip(),
                "sarcasm": bool(int(float(row["Sarcasm"]))),
                "show": str(row["SHOW"]).strip() if pd.notna(row["SHOW"]) else "",
            }))

    mus_texts = [str(v["utterance"]).strip() for _, v in mus_items]
    mus_y = np.array([1 if v["sarcasm"] else 0 for _, v in mus_items], dtype=np.int64)
    mus_groups = np.array([mustard_episode_group(k, v.get("show", "")) for k, v in mus_items])

    return figlang_pairs, pod_texts, pod_y, pod_eps, mus_texts, mus_y, mus_groups


class SimpleTextDS(Dataset):
    def __init__(self, texts: list[str], labels: np.ndarray, tok, max_len: int = 96) -> None:
        enc = tok(texts, truncation=True, max_length=max_len, padding=False)
        self.ids = enc["input_ids"]
        self.masks = enc["attention_mask"]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {"input_ids": self.ids[idx], "attention_mask": self.masks[idx], "label": int(self.labels[idx])}


def make_collate(pad_id: int):
    def collate(batch: list[dict]) -> dict:
        mx = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [pad_id] * (mx - len(b["input_ids"])) for b in batch]
        masks = [b["attention_mask"] + [0] * (mx - len(b["attention_mask"])) for b in batch]
        labels = [b["label"] for b in batch]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    return collate


@torch.inference_mode()
def predict_logits(model, texts: list[str], tok, device: str, batch_size: int = 64, max_len: int = 96) -> np.ndarray:
    model.eval()
    out_l = []
    use_amp = device == "cuda"
    for i in range(0, len(texts), batch_size):
        inp = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                lg = model(**inp).logits
        else:
            lg = model(**inp).logits
        out_l.append(lg.float().cpu().numpy())
    return np.vstack(out_l).astype("float32")


def train_one_model(
    model_name: str,
    tok,
    tr_texts: list[str],
    tr_y: np.ndarray,
    va_pod_texts: list[str] | None,
    va_pod_y: np.ndarray | None,
    va_mus_texts: list[str] | None,
    va_mus_y: np.ndarray | None,
    device: str,
    epochs: int,
    batch_size: int,
    seed: int,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    ds_tr = SimpleTextDS(tr_texts, tr_y, tok)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, collate_fn=make_collate(tok.pad_token_id))

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = len(dl_tr) * epochs
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.08 * total_steps), num_training_steps=total_steps)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_score = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        for batch in dl_tr:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            yb = batch["labels"].to(device)
            opt.zero_grad()
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    loss = crit(model(input_ids=ids, attention_mask=mask).logits, yb)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss = crit(model(input_ids=ids, attention_mask=mask).logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        if va_pod_texts is not None and va_mus_texts is not None:
            lg_p = predict_logits(model, va_pod_texts, tok, device)
            lg_m = predict_logits(model, va_mus_texts, tok, device)
            auc_p = roc_auc_score(va_pod_y, softmax_np(lg_p, 1.0)[:, 1])
            auc_m = roc_auc_score(va_mus_y, softmax_np(lg_m, 1.0)[:, 1])
            score = 0.5 * auc_p + 0.5 * auc_m
            print(f"    Epoche {ep}/{epochs}: Val PodSarc AUC={auc_p:.4f} | MUStARD++ AUC={auc_m:.4f}", flush=True)
            if score > best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="roberta-base", help="Backbone (z. B. roberta-base oder microsoft/deberta-v3-base)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    figlang_pairs, pod_texts, pod_y, pod_eps, mus_texts, mus_y, mus_groups = ensure_text_datasets()

    # Exakt derselbe Episoden-Split wie in train_multidomain_sarcasm.py & train_vocal_sarcasm.py!
    pod_te_mask = np.isin(pod_eps, list(PODSARC_TEST_EPISODES))
    pod_tr_idx = np.where(~pod_te_mask)[0]
    pod_te_idx = np.where(pod_te_mask)[0]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    mus_tr_idx, mus_te_idx = next(gss.split(mus_texts, mus_y, groups=mus_groups))

    pod_tr_texts = [pod_texts[i] for i in pod_tr_idx]
    pod_tr_y, pod_tr_eps = pod_y[pod_tr_idx], pod_eps[pod_tr_idx]
    pod_te_texts, pod_te_y = [pod_texts[i] for i in pod_te_idx], pod_y[pod_te_idx]

    mus_tr_texts = [mus_texts[i] for i in mus_tr_idx]
    mus_tr_y, mus_tr_grp = mus_y[mus_tr_idx], mus_groups[mus_tr_idx]
    mus_te_texts, mus_te_y = [mus_texts[i] for i in mus_te_idx], mus_y[mus_te_idx]

    fig_texts = [t for t, _ in figlang_pairs]
    fig_y = np.array([y for _, y in figlang_pairs], dtype=np.int64)

    device = get_device()
    tok = AutoTokenizer.from_pretrained(args.model)
    print(
        f"Starte Säule 1 (Text-Sarkasmus-Experte {args.model}) auf {device}:\n"
        f"  FigLang2020:     {len(fig_texts)} Sätze\n"
        f"  PodSarc Train:   {len(pod_tr_texts)} Sätze (27 Episoden) | Test: {len(pod_te_texts)} (Episoden 78–80)\n"
        f"  MUStARD++ Train: {len(mus_tr_texts)} Sätze (4x balanciert) | Test: {len(mus_te_texts)} (Episoden-Blöcke)",
        flush=True,
    )

    gkf_p = GroupKFold(n_splits=5)
    gkf_m = GroupKFold(n_splits=5)
    oof_p = np.zeros((len(pod_tr_texts), 2), dtype="float32")
    oof_m = np.zeros((len(mus_tr_texts), 2), dtype="float32")
    te_p_logits_l, te_m_logits_l = [], []
    t0 = time.perf_counter()

    for fold, ((tr_p, va_p), (tr_m, va_m)) in enumerate(
        zip(gkf_p.split(pod_tr_texts, pod_tr_y, groups=pod_tr_eps), gkf_m.split(mus_tr_texts, mus_tr_y, groups=mus_tr_grp))
    ):
        print(f"\n--- Fold {fold + 1}/5 ---", flush=True)
        fold_texts = fig_texts + [pod_tr_texts[i] for i in tr_p] + [mus_tr_texts[i] for i in tr_m] * 4
        fold_y = np.concatenate([fig_y, pod_tr_y[tr_p], np.tile(mus_tr_y[tr_m], 4)])

        va_p_txt = [pod_tr_texts[i] for i in va_p]
        va_m_txt = [mus_tr_texts[i] for i in va_m]

        model = train_one_model(
            args.model, tok, fold_texts, fold_y,
            va_p_txt, pod_tr_y[va_p], va_m_txt, mus_tr_y[va_m],
            device, args.epochs, args.batch_size, SEED + fold,
        )
        oof_p[va_p] = predict_logits(model, va_p_txt, tok, device)
        oof_m[va_m] = predict_logits(model, va_m_txt, tok, device)
        te_p_logits_l.append(predict_logits(model, pod_te_texts, tok, device))
        te_m_logits_l.append(predict_logits(model, mus_te_texts, tok, device))

        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    oof_comb = np.concatenate([oof_p, np.repeat(oof_m, 4, axis=0)], axis=0)
    y_oof_comb = np.concatenate([pod_tr_y, np.repeat(mus_tr_y, 4, axis=0)], axis=0)
    T = float(calibrate_temperature(oof_comb, y_oof_comb))

    te_p_probs = softmax_np(np.mean(te_p_logits_l, axis=0), T)
    te_m_probs = softmax_np(np.mean(te_m_logits_l, axis=0), T)

    print(f"\n5-Fold OOF + Ensemble fertig in {(time.perf_counter() - t0) / 60:.1f} Min. (T={T:.2f}).")
    print("\n=========================================================================")
    print("SÄULE 1: NUR TEXT (TEXT-SARKASMUS BLIND-TEST, 0 % CONTEXT LEAKAGE)")
    print("=========================================================================")
    res_pod = eval_split("PodSarc Text-Only (Episoden 78–80)", te_p_probs, pod_te_y)
    res_mus = eval_split("MUStARD++ Text-Only (TV-Episoden-Blöcke)", te_m_probs, mus_te_y)

    # Leak-freie OOF & Blind-Test Scores speichern (~60 KB!)
    out_oof = DATA_DIR / "text_sarcasm_oof_and_test.npz"
    np.savez(
        out_oof,
        pod_oof=softmax_np(oof_p, T)[:, 1].astype("float32"),
        pod_test=te_p_probs[:, 1].astype("float32"),
        mus_oof=softmax_np(oof_m, T)[:, 1].astype("float32"),
        mus_test=te_m_probs[:, 1].astype("float32"),
        temperature=np.array([T], dtype="float32"),
    )
    print(f"Gespeichert: {out_oof} ({out_oof.stat().st_size / 1024:.1f} KB)", flush=True)

    # Produktiv-Einzelmodell auf dem gesamten Trainings-Pool (ohne Test-Episoden!) für schnelle Live-Demo speichern
    print("\nTrainiere kompaktes Einzelmodell auf dem gesamten Trainings-Pool für die Live-Demo …", flush=True)
    full_tr_texts = fig_texts + pod_tr_texts + mus_tr_texts * 4
    full_tr_y = np.concatenate([fig_y, pod_tr_y, np.tile(mus_tr_y, 4)])
    prod_model = train_one_model(
        args.model, tok, full_tr_texts, full_tr_y,
        None, None, None, None,
        device, args.epochs, args.batch_size, SEED,
    )
    out_dir = CHECKPOINT_DIR / "text_sarcasm_ft"
    out_dir.mkdir(parents=True, exist_ok=True)
    prod_model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    (out_dir / "meta.json").write_text(json.dumps({"backbone": args.model, "temperature": T}, indent=2))
    print(f"Produktiv-Modell gespeichert: {out_dir}", flush=True)

    save_results("text_sarcasm_ft", {
        "modality": "text_only",
        "backbone": args.model,
        "epochs": args.epochs,
        "temperature": T,
        "n_train_total": int(len(full_tr_texts)),
        "blind_podsarc_3_episodes": res_pod,
        "blind_mustard_pp_episodes": res_mus,
    })


if __name__ == "__main__":
    main()
