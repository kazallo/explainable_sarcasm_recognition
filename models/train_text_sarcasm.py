"""Säule 1: 2-Stufen Text-Sarkasmus-Experte (Curriculum-Training auf ~96.700 + ~11.000 Sätzen).

Stufe 1 (Großes Text-Sarkasmus-Vortraining, ~96.700 Sätze, 1x auf CUDA):
  - SARC (daniel2588/sarcasm, 80.000 balancierte Reddit-Sätze aus >1 Mio.)
  - FigLang2020 (Reddit + Twitter, 9.400 Sätze)
  - iSarcasmEval (SemEval-2022, ~3.468 selbst-gelabelte Alltags-Ironie-Sätze)
  - TweetEval Irony (~3.800 englische Ironie-Sätze)

Stufe 2 (Feinschliff auf gesprochene Sprache, 5-Fold streng Episoden-getrennt):
  - Startet direkt vom Stufe-1-Checkpoint (checkpoints/text_sarcasm_stage1/)
  - Trainiert auf PodSarc Train (27 Episoden 51..77, n=9.998) + MUStARD++ Train (80 % TV-Blöcke, 4x)
  - Testet 100 % blind & ohne Context Leakage auf PodSarc Episoden 78–80 (n=1.026) & MUStARD++ Test-Blöcken (n=260)

Erzeugt:
  - data/text_sarcasm_oof_and_test.npz (~60 KB: leak-freie OOF- & Blind-Test-Scores für die 3-Säulen-Fusion)
  - checkpoints/text_sarcasm_ft/ (kompaktes Produktiv-Modell für die Live-Demo + Wort-Highlighting)
  - results/text_sarcasm_ft.json

Aufruf auf dem GPU-Server:
  git pull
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

SARC_PARQUET_URL = "https://huggingface.co/datasets/daniel2588/sarcasm/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
ISARCASM_CSV_URL = "https://raw.githubusercontent.com/iabufarha/iSarcasmEval/main/train/train.En.csv"
TWEETEVAL_IRONY_URLS = {
    "tweeteval_irony_train.parquet": "https://huggingface.co/datasets/cardiffnlp/tweet_eval/resolve/refs%2Fconvert%2Fparquet/irony/train/0000.parquet",
    "tweeteval_irony_val.parquet": "https://huggingface.co/datasets/cardiffnlp/tweet_eval/resolve/refs%2Fconvert%2Fparquet/irony/validation/0000.parquet",
    "tweeteval_irony_test.parquet": "https://huggingface.co/datasets/cardiffnlp/tweet_eval/resolve/refs%2Fconvert%2Fparquet/irony/test/0000.parquet",
}
FIGLANG_URLS = {
    "figlang_reddit_train.jsonl": "https://huggingface.co/datasets/tasksource/figlang2020-sarcasm/resolve/main/sarcasm_detection_shared_task_reddit_training.jsonl",
    "figlang_twitter_train.jsonl": "https://huggingface.co/datasets/tasksource/figlang2020-sarcasm/resolve/main/sarcasm_detection_shared_task_twitter_training.jsonl",
}
MUSTARD_PP_CSV_URL = "https://raw.githubusercontent.com/cfiltnlp/MUStARD_Plus_Plus/main/mustard++_text.csv"
PODSARC_ANNOT_ID = "1rOSU0YhINRQQdUEFYibq6hC0H41a0PqH"


def _download_if_missing(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1_000:
        return
    print(f"Lade {dest.name} herunter …", flush=True)
    urllib.request.urlretrieve(url, dest)


def load_stage1_pretrain_texts(sarc_n: int = 80_000) -> tuple[list[str], np.ndarray]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    texts: list[str] = []
    labels: list[int] = []

    # 1. SARC (1 Mio. -> sarc_n balanciert gesampelt)
    sarc_p = DATA_DIR / "sarc_1m.parquet"
    _download_if_missing(SARC_PARQUET_URL, sarc_p)
    df_sarc = pd.read_parquet(sarc_p, columns=["comment", "label"])
    df_sarc = df_sarc.dropna(subset=["comment", "label"])
    df_sarc["comment"] = df_sarc["comment"].astype(str).str.strip()
    df_sarc = df_sarc[df_sarc["comment"].str.len() >= 12]
    half = sarc_n // 2
    s_pos = df_sarc[df_sarc["label"] == 1].sample(n=min(half, int((df_sarc["label"] == 1).sum())), random_state=SEED)
    s_neg = df_sarc[df_sarc["label"] == 0].sample(n=min(half, int((df_sarc["label"] == 0).sum())), random_state=SEED)
    df_sub = pd.concat([s_pos, s_neg], ignore_index=True)
    texts.extend(df_sub["comment"].tolist())
    labels.extend(df_sub["label"].astype(int).tolist())
    print(f"  SARC gesampelt:       {len(df_sub)} Sätze", flush=True)

    # 2. FigLang2020 (Reddit + Twitter)
    n_fig = 0
    for fname, url in FIGLANG_URLS.items():
        fp = DATA_DIR / fname
        _download_if_missing(url, fp)
        with open(fp) as f:
            for line in f:
                r = json.loads(line)
                txt = str(r.get("response", "")).replace("@USER", "").strip()
                if txt:
                    texts.append(txt)
                    labels.append(1 if r.get("label") == "SARCASM" else 0)
                    n_fig += 1
    print(f"  FigLang2020:          {n_fig} Sätze", flush=True)

    # 3. iSarcasmEval (SemEval-2022)
    isarc_p = DATA_DIR / "isarcasm_en_train.csv"
    _download_if_missing(ISARCASM_CSV_URL, isarc_p)
    df_is = pd.read_csv(isarc_p).dropna(subset=["tweet", "sarcastic"])
    n_is = 0
    for _, row in df_is.iterrows():
        t = str(row["tweet"]).strip()
        if t:
            texts.append(t)
            labels.append(int(row["sarcastic"]))
            n_is += 1
    print(f"  iSarcasmEval:         {n_is} Sätze", flush=True)

    # 4. TweetEval Irony
    n_te = 0
    for fname, url in TWEETEVAL_IRONY_URLS.items():
        fp = DATA_DIR / fname
        _download_if_missing(url, fp)
        df_t = pd.read_parquet(fp)
        for _, row in df_t.iterrows():
            t = str(row["text"]).replace("@user", "").strip()
            if t:
                texts.append(t)
                labels.append(int(row["label"]))
                n_te += 1
    print(f"  TweetEval Irony:      {n_te} Sätze", flush=True)

    return texts, np.array(labels, dtype=np.int64)


def load_spoken_datasets() -> tuple[list[str], np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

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

    mus_json = DATA_DIR / "mustard_pp_sarcasm.json"
    if mus_json.exists():
        with open(mus_json) as f:
            mus_meta = json.load(f)
        mus_items = [(k, v) for k, v in mus_meta.items() if k.endswith("_u")]
    else:
        csv_path = DATA_DIR / "mustard_pp_text.csv"
        _download_if_missing(MUSTARD_PP_CSV_URL, csv_path)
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

    return pod_texts, pod_y, pod_eps, mus_texts, mus_y, mus_groups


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
    init_model_path: str,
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
    lr: float,
    seed: int,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    ds_tr = SimpleTextDS(tr_texts, tr_y, tok)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, collate_fn=make_collate(tok.pad_token_id))

    model = AutoModelForSequenceClassification.from_pretrained(init_model_path, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(dl_tr) * epochs
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.08 * total_steps), num_training_steps=total_steps)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_score = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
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
            print(f"    Epoche {ep}/{epochs} ({time.perf_counter()-ep_t0:.0f}s): Val PodSarc AUC={auc_p:.4f} | MUStARD++ AUC={auc_m:.4f}", flush=True)
            if score > best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            print(f"    Epoche {ep}/{epochs} fertig ({time.perf_counter()-ep_t0:.0f}s)", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="roberta-base")
    parser.add_argument("--sarc-n", type=int, default=80_000, help="Anzahl balancierter SARC-Sätze in Stufe 1")
    parser.add_argument("--pretrain-epochs", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = get_device()
    tok = AutoTokenizer.from_pretrained(args.model)

    # --- STUFE 1: Großes Text-Sarkasmus-Vortraining (~96.700 Sätze) ---
    stage1_dir = CHECKPOINT_DIR / "text_sarcasm_stage1"
    if (stage1_dir / "config.json").exists():
        print(f"Nutze vorhandenen Stufe-1-Checkpoint: {stage1_dir}", flush=True)
    else:
        print(f"\n=== STUFE 1: Text-Sarkasmus-Vortraining ({args.model}) auf {device} ===", flush=True)
        s1_texts, s1_y = load_stage1_pretrain_texts(sarc_n=args.sarc_n)
        print(f"Gesamt Stufe 1: {len(s1_texts)} Sätze ({int(s1_y.sum())} sarkastisch / {int((s1_y == 0).sum())} nicht)", flush=True)
        t_s1 = time.perf_counter()
        s1_model = train_one_model(
            args.model, tok, s1_texts, s1_y,
            None, None, None, None,
            device, args.pretrain_epochs, args.batch_size, lr=2e-5, seed=SEED,
        )
        stage1_dir.mkdir(parents=True, exist_ok=True)
        s1_model.save_pretrained(stage1_dir)
        tok.save_pretrained(stage1_dir)
        print(f"Stufe 1 gespeichert in {stage1_dir} ({(time.perf_counter()-t_s1)/60:.1f} Min.)", flush=True)
        del s1_model
        if device == "cuda":
            torch.cuda.empty_cache()

    # --- STUFE 2: Feinschliff auf gesprochene Sprache (streng Episoden-getrennt!) ---
    pod_texts, pod_y, pod_eps, mus_texts, mus_y, mus_groups = load_spoken_datasets()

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

    print(
        f"\n=== STUFE 2: 5-Fold Episoden-getrennter Feinschliff auf gesprochener Sprache ===\n"
        f"  PodSarc Train:   {len(pod_tr_texts)} Sätze (27 Episoden) | Test: {len(pod_te_texts)} (Episoden 78–80)\n"
        f"  MUStARD++ Train: {len(mus_tr_texts)} Sätze (4x balanciert) | Test: {len(mus_te_texts)} (TV-Blöcke)",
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
        fold_texts = [pod_tr_texts[i] for i in tr_p] + [mus_tr_texts[i] for i in tr_m] * 4
        fold_y = np.concatenate([pod_tr_y[tr_p], np.tile(mus_tr_y[tr_m], 4)])

        va_p_txt = [pod_tr_texts[i] for i in va_p]
        va_m_txt = [mus_tr_texts[i] for i in va_m]

        model = train_one_model(
            str(stage1_dir), tok, fold_texts, fold_y,
            va_p_txt, pod_tr_y[va_p], va_m_txt, mus_tr_y[va_m],
            device, args.epochs, batch_size=32, lr=1.5e-5, seed=SEED + fold,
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

    print(f"\nStufe 2 fertig in {(time.perf_counter() - t0) / 60:.1f} Min. (T={T:.2f}).")
    print("\n=========================================================================")
    print("SÄULE 1: NUR TEXT (2-STUFEN ~100k TEXT-SARKASMUS, 0 % CONTEXT LEAKAGE)")
    print("=========================================================================")
    res_pod = eval_split("PodSarc Text-Only (Episoden 78–80)", te_p_probs, pod_te_y)
    res_mus = eval_split("MUStARD++ Text-Only (TV-Episoden-Blöcke)", te_m_probs, mus_te_y)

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

    # Produktiv-Einzelmodell auf dem gesamten Trainings-Pool (ohne Test-Episoden!) für die Live-Demo speichern
    print("\nTrainiere kompaktes Einzelmodell für die Live-Demo (ohne Test-Episoden) …", flush=True)
    full_tr_texts = pod_tr_texts + mus_tr_texts * 4
    full_tr_y = np.concatenate([pod_tr_y, np.tile(mus_tr_y, 4)])
    prod_model = train_one_model(
        str(stage1_dir), tok, full_tr_texts, full_tr_y,
        None, None, None, None,
        device, args.epochs, batch_size=32, lr=1.5e-5, seed=SEED,
    )
    out_dir = CHECKPOINT_DIR / "text_sarcasm_ft"
    out_dir.mkdir(parents=True, exist_ok=True)
    prod_model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    (out_dir / "meta.json").write_text(json.dumps({"backbone": args.model, "temperature": T, "stage1_sarc_n": args.sarc_n}, indent=2))
    print(f"Produktiv-Modell gespeichert: {out_dir}", flush=True)

    save_results("text_sarcasm_ft", {
        "modality": "text_only_2stage_curriculum",
        "backbone": args.model,
        "stage1_sarc_n": args.sarc_n,
        "pretrain_epochs": args.pretrain_epochs,
        "epochs": args.epochs,
        "temperature": T,
        "blind_podsarc_3_episodes": res_pod,
        "blind_mustard_pp_episodes": res_mus,
    })


if __name__ == "__main__":
    main()
