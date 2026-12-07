"""Web-Demo: Eigene Aussagen im Browser aufnehmen und Stimm-Modell + Text-Modell + Diskrepanz testen.

Funktionen:
  1. Stimm-Emotionsmodell (`best_*.pt`, Standard: 4 Merkmale ohne MELD mit Sprecher-Normierung, 90,8 % UAR)
  2. Live-Sprecher-Normierung über die bisherigen Aufnahmen des Sprechers (mit Bayes-Glättung ab Aufnahme 1)
  3. Automatische englische Spracherkennung (`openai/whisper-base.en`), falls kein Text eingetippt wurde
  4. Neues reines Text-Emotions- & Valenz-Modell (`checkpoints/text_emotion.pt` auf `roberta-base` ohne MELD)
  5. Diskrepanz-Analyse (Stimm-Emotion & Stimm-Valenz vs. wörtliche Text-Emotion & Text-Valenz als Ironie-Signal)

Starten mit:  uv run demos/audio_demo.py
Dann im Browser http://127.0.0.1:8000 öffnen.
"""

import argparse
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory
from transformers import (
    AutoFeatureExtractor,
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    HubertModel,
    Wav2Vec2Model,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = ROOT / "checkpoints"
sys.path.extend([str(ROOT / "data_preprocessing"), str(ROOT / "Data_Preprocessing"), str(ROOT / "models"), str(ROOT / "features")])

from audio import SAMPLE_RATE, load_audio  # noqa: E402
from build_text_contrast_csv import split_into_two_parts  # noqa: E402
from extract_audeering import MODEL_NAME as AUDEERING_NAME, EmotionModel, embed_one as embed_audeering  # noqa: E402
from extract_prosody import extract_prosody, extract_prosody_contour  # noqa: E402
from extract_text_contrast import build_contrast_features  # noqa: E402
from extract_text_v2 import pool_roberta_v2  # noqa: E402
from train_best import FusionNet, softmax_np  # noqa: E402
from train_mlp import EmotionMLP, LayerMixMLP  # noqa: E402
from train_text import TextEmotionValenceNet  # noqa: E402
from finetune_text import RobertaEmotionValenceModel  # noqa: E402
from train_text_contrast import TextContrastNet  # noqa: E402
from expert_deadpan import analyze_prosody_style  # noqa: E402
from expert_hyperbole import analyze_hyperbole  # noqa: E402
from expert_commonsense import analyze_commonsense  # noqa: E402
from expert_llm_commonsense import analyze_commonsense_llm, get_llm_commonsense  # noqa: E402
from train_prosody_style import ProsodyStyleMLP  # noqa: E402
from train_hyperbole import HyperboleMLP  # noqa: E402
from train_rhetorical import RhetoricalMLP  # noqa: E402
from train_sarcasm_meta import SarcasmMetaMLP  # noqa: E402
from train_vocal_sarcasm import VOCAL_EXPLICIT_COLS, VocalSarcasmMLP  # noqa: E402
from train_3pillar_fusion import ThreePillarFusionMLP, build_3pillar_matrix  # noqa: E402

ENCODERS = {
    "hubert": ("facebook/hubert-large-ll60k", HubertModel),
    "wav2vec": ("facebook/wav2vec2-large-robust", Wav2Vec2Model),
}
WHISPER_NAME = "openai/whisper-base.en"
MIN_SECONDS = 0.5
MAX_SECONDS = 30.0
PRIOR_WEIGHT_MEAN = 1.0
PRIOR_WEIGHT_STD = 3.0


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_hf(cls, name: str, **kwargs):
    """Lädt zuerst direkt aus dem lokalen HuggingFace-Cache (keine Netzwerk-Wartezeit)."""
    try:
        return cls.from_pretrained(name, local_files_only=True, **kwargs)
    except Exception:
        return cls.from_pretrained(name, **kwargs)


class AudioEncoder:
    def __init__(self, key: str) -> None:
        model_name, model_class = ENCODERS[key]
        self.device = pick_device()
        print(f"Lade {model_name} auf {self.device} …", flush=True)
        self.extractor = load_hf(AutoFeatureExtractor, model_name)
        self.model = load_hf(model_class, model_name).to(self.device).eval()

    @torch.inference_mode()
    def embed_mean_and_ms(self, wave: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Liefert (mean, mean+std) über die Zeit: (Schichten, 1024) und (Schichten, 2048) in float16."""
        inputs = self.extractor(wave, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        hidden = self.model(inputs.input_values.to(self.device), output_hidden_states=True).hidden_states
        layers = torch.stack(hidden).squeeze(1).float()
        mean = layers.mean(dim=1)
        std = layers.std(dim=1, unbiased=False)
        ms = torch.cat([mean, std], dim=-1)
        return (
            mean.cpu().numpy().astype("float16"),
            ms.cpu().numpy().astype("float16"),
        )


app = Flask(__name__)
encoders: dict[str, AudioEncoder] = {}
audeering_pair: tuple[EmotionModel, object, str] | None = None
whisper_pair: tuple[WhisperForConditionalGeneration, WhisperProcessor, str] | None = None
text_bundle: dict | None = None
bundles: dict[str, dict] = {}
speaker_clips: list[dict] = []
next_clip_id = 1
infer_lock = threading.Lock()


def get_encoder(key: str) -> AudioEncoder:
    if key not in encoders:
        encoders[key] = AudioEncoder(key)
    return encoders[key]


def get_audeering():
    global audeering_pair
    if audeering_pair is None:
        dev = pick_device()
        print(f"Lade {AUDEERING_NAME} auf {dev} …", flush=True)
        proc = load_hf(AutoFeatureExtractor, AUDEERING_NAME)
        mod = EmotionModel(AUDEERING_NAME).to(dev).eval()
        audeering_pair = (mod, proc, dev)
    return audeering_pair


def get_whisper():
    global whisper_pair
    if whisper_pair is None:
        dev = pick_device()
        print(f"Lade Spracherkennung {WHISPER_NAME} auf {dev} …", flush=True)
        proc = load_hf(WhisperProcessor, WHISPER_NAME)
        mod = load_hf(WhisperForConditionalGeneration, WHISPER_NAME).to(dev).eval()
        whisper_pair = (mod, proc, dev)
    return whisper_pair


@torch.inference_mode()
def transcribe_english(wave: np.ndarray) -> str:
    """Erkennt den gesprochenen englischen Satz aus dem Audio-Signal."""
    mod, proc, dev = get_whisper()
    inputs = proc(wave, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    ids = mod.generate(inputs.input_features.to(dev), max_new_tokens=64)
    text = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
    return text


def get_text_bundle() -> dict | None:
    """Lädt checkpoints/text_emotion.pt + roberta-base für die wörtliche Text-Emotion & Text-Valenz."""
    global text_bundle
    if text_bundle is not None:
        return text_bundle
    path = CHECKPOINT_DIR / "text_emotion.pt"
    if not path.exists():
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "states" not in ckpt:
        return None
    model_name = ckpt.get("model_name", "roberta-base")
    dev = pick_device()
    print(f"Lade Text-Encoder {model_name} auf {dev} …", flush=True)
    tokenizer = load_hf(AutoTokenizer, model_name)
    encoder = load_hf(AutoModel, model_name).to(dev).eval()
    mean = np.asarray(ckpt["mean"], dtype="float32")
    std = np.asarray(ckpt["std"], dtype="float32")
    emotions = list(ckpt["emotions"])
    heads = []
    for state in ckpt["states"]:
        m = TextEmotionValenceNet(len(mean), len(emotions))
        m.load_state_dict(state)
        m.eval()
        heads.append(m)
    text_bundle = {
        "tokenizer": tokenizer,
        "encoder": encoder,
        "device": dev,
        "mean": mean,
        "std": std,
        "heads": heads,
        "emotions": emotions,
        "temperature": float(ckpt.get("temperature", 1.0)),
        "feature_mode": ckpt.get("feature_mode", "v1"),
        "contrast": None,
    }
    c_path = CHECKPOINT_DIR / "text_contrast.pt"
    if c_path.exists():
        c_ckpt = torch.load(c_path, map_location="cpu", weights_only=False)
        c_heads = []
        n_emb = int(c_ckpt.get("n_emb", 3072))
        n_mood = int(c_ckpt.get("n_mood", 26))
        for st in c_ckpt["states"]:
            cm = TextContrastNet(n_emb, n_mood)
            cm.load_state_dict(st)
            cm.eval()
            c_heads.append(cm)
        text_bundle["contrast"] = {
            "mean": np.asarray(c_ckpt["mean"], dtype="float32"),
            "std": np.asarray(c_ckpt["std"], dtype="float32"),
            "heads": c_heads,
            "classes": list(c_ckpt["classes"]),
            "temperature": float(c_ckpt.get("temperature", 1.0)),
        }
    text_bundle["hyperbole"] = load_mlp_expert(CHECKPOINT_DIR / "text_hyperbole.pt", HyperboleMLP)
    text_bundle["rhetorical"] = load_mlp_expert(CHECKPOINT_DIR / "text_rhetorical.pt", RhetoricalMLP)

    ft_dir = CHECKPOINT_DIR / "text_emotion_ft"
    if (ft_dir / "heads.pt").exists() and (ft_dir / "encoder").exists():
        print(f"Lade feinabgestimmtes Text-Emotionsmodell (roberta-large) auf {dev} …", flush=True)
        ft_model = RobertaEmotionValenceModel(str(ft_dir / "encoder"), len(emotions)).to(dev)
        h_ckpt = torch.load(ft_dir / "heads.pt", map_location=dev, weights_only=False)
        ft_model.head_trunk.load_state_dict(h_ckpt["head_trunk"])
        ft_model.emotion_head.load_state_dict(h_ckpt["emotion_head"])
        ft_model.valence_head.load_state_dict(h_ckpt["valence_head"])
        ft_model.eval()
        text_bundle["ft_model"] = ft_model
        text_bundle["ft_temp"] = float(h_ckpt.get("temperature", 1.0))
    else:
        text_bundle["ft_model"] = None
        text_bundle["ft_temp"] = 1.0
    return text_bundle


_extra_experts: dict[str, dict | None] = {}


def load_mlp_expert(path: Path, model_cls) -> dict | None:
    if not path.exists():
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    labels = list(ckpt.get("classes") or ckpt.get("styles") or [])
    models = []
    for st in ckpt["states"]:
        m = model_cls(int(ckpt["in_dim"]), len(labels))
        m.load_state_dict(st)
        m.eval()
        models.append(m)
    return {
        "models": models,
        "mean": np.asarray(ckpt["mean"], dtype="float32"),
        "std": np.asarray(ckpt["std"], dtype="float32"),
        "classes": labels,
        "temperature": float(ckpt.get("temperature", 1.0)),
    }


def predict_mlp_expert(expert: dict, vec: np.ndarray) -> np.ndarray:
    x = torch.from_numpy((vec.astype("float32").reshape(1, -1) - expert["mean"]) / expert["std"]).float()
    with torch.no_grad():
        logits = np.mean([m(x).numpy() for m in expert["models"]], axis=0)
    return softmax_np(logits, expert["temperature"])[0]


SHAP_GROUPS = [
    ("Valenz-Lücke (Stimme vs. Text)", [24, 25, 26]),
    ("Stimm-Emotion & Tonfall", [0, 1, 2, 3, 4, 5, 6]),
    ("Text-Emotion & Valenz", [7, 8, 9, 10, 11]),
    ("Prosodie-Stil (Deadpan/Theatralisch)", [14, 15, 16]),
    ("Stimmqualität & Tempo (HNR/Jitter)", [20, 21, 22, 23]),
    ("Stimmverlauf (Satzanfang vs. Ende)", [27, 28, 29, 30, 31, 32]),
    ("Übertreibung (Hyperbel)", [17]),
    ("Alltags-Widerspruch (Common Sense)", [18]),
    ("Rhetorische Frage", [19]),
    ("Innerer Text-Bruch", [12, 13]),
    ("Stimm-Embeddings (audEERING)", list(range(33, 1057))),
    ("Text-Embeddings (RoBERTa-Large)", list(range(1057, 2081))),
]


SHAP_GROUPS_3PILLAR = [
    ("Säule 1: Text-Sarkasmus (~97k Modell)", [0]),
    ("Säule 2: Vokaler Sarkasmus (Audio-Only)", [1]),
    ("Säulen-Zusammenspiel (Text × Stimme)", [2, 3]),
    ("Valenz-Lücke (Stimme vs. Text)", [24, 25, 26]),
    ("Stimm-Emotion & Tonfall", [4, 5, 6, 7, 8, 9, 10]),
    ("Wörtliche Text-Emotion & Valenz", [11, 12, 13, 14, 15]),
    ("Innerer Text-Valenz-Kontrast", [16, 17]),
    ("Prosodie-Stil (Deadpan/Theatralisch)", [18, 19, 20]),
    ("Stimmverlauf (Satzanfang vs. Ende)", [27, 28, 29, 30, 31, 32]),
    ("Übertreibung (Hyperbel)", [21]),
    ("Weltwissen-LLM (Qwen2.5)", [22]),
    ("Rhetorische Frage", [23]),
]


def explain_sarcasm_shap(meta_mlp: dict, meta_vec: np.ndarray, groups: list | None = None) -> list[dict]:
    """Berechnet schnelle Baseline-SHAP/Ablations-Beiträge pro Experte in einem Forward-Pass (< 0,2 ms)."""
    use_groups = groups if groups is not None else SHAP_GROUPS
    active_groups = [(lbl, cols) for lbl, cols in use_groups if max(cols) < len(meta_vec)]
    x_norm = ((meta_vec.astype("float32") - meta_mlp["mean"]) / meta_mlp["std"]).reshape(1, -1)
    batch = np.repeat(x_norm, 1 + len(active_groups), axis=0)
    for row_idx, (_, cols) in enumerate(active_groups, start=1):
        batch[row_idx, cols] = 0.0  # Neutralisierung auf Datensatz-Mittelwert
    xt = torch.from_numpy(batch).float()
    with torch.no_grad():
        logits = np.mean([m(xt).numpy() for m in meta_mlp["models"]], axis=0)
    probs = softmax_np(logits, meta_mlp["temperature"])[:, 1]
    base_p = float(probs[0])
    contribs = []
    for idx, (label, _) in enumerate(active_groups, start=1):
        delta = (base_p - float(probs[idx])) * 100.0
        contribs.append({"name": label, "impact": round(delta, 1)})
    contribs.sort(key=lambda item: abs(item["impact"]), reverse=True)
    return contribs


def get_prosody_expert() -> dict | None:
    if "prosody" not in _extra_experts:
        _extra_experts["prosody"] = load_mlp_expert(CHECKPOINT_DIR / "prosody_style.pt", ProsodyStyleMLP)
    return _extra_experts["prosody"]


def get_sarcasm_meta() -> dict | None:
    if "sarcasm_meta" not in _extra_experts:
        _extra_experts["sarcasm_meta"] = load_mlp_expert(CHECKPOINT_DIR / "sarcasm_meta.pt", SarcasmMetaMLP)
    return _extra_experts["sarcasm_meta"]


def get_vocal_sarcasm_expert() -> dict | None:
    if "vocal_sarcasm" not in _extra_experts:
        _extra_experts["vocal_sarcasm"] = load_mlp_expert(CHECKPOINT_DIR / "vocal_sarcasm.pt", VocalSarcasmMLP)
    return _extra_experts["vocal_sarcasm"]


def get_3pillar_meta() -> dict | None:
    if "sarcasm_3pillar" not in _extra_experts:
        _extra_experts["sarcasm_3pillar"] = load_mlp_expert(CHECKPOINT_DIR / "sarcasm_3pillar.pt", ThreePillarFusionMLP)
    return _extra_experts["sarcasm_3pillar"]


def get_text_sarcasm_model() -> dict | None:
    if "text_sarcasm_ft" not in _extra_experts:
        ts_dir = CHECKPOINT_DIR / "text_sarcasm_ft"
        if not (ts_dir / "config.json").exists():
            _extra_experts["text_sarcasm_ft"] = None
            return None
        dev = pick_device()
        print(f"Lade Säule 1 Text-Sarkasmus-Modell (~97k 2-Stufen) auf {dev} …", flush=True)
        tok = AutoTokenizer.from_pretrained(str(ts_dir), local_files_only=True)
        mod = AutoModelForSequenceClassification.from_pretrained(str(ts_dir), local_files_only=True).to(dev).eval()
        temp = 1.0
        meta_p = ts_dir / "meta.json"
        if meta_p.exists():
            temp = float(json.loads(meta_p.read_text()).get("temperature", 1.0))
        _extra_experts["text_sarcasm_ft"] = {"tokenizer": tok, "model": mod, "device": dev, "temperature": temp}
    return _extra_experts["text_sarcasm_ft"]


@torch.inference_mode()
def predict_text_sarcasm_with_highlights(text: str) -> dict | None:
    """Berechnet Säule 1 (Text-Sarkasmus 0..1) + Auslösewörter via 1-Batch Leave-One-Word-Out."""
    ts = get_text_sarcasm_model()
    if ts is None:
        return None
    tok, mod, dev, temp = ts["tokenizer"], ts["model"], ts["device"], ts["temperature"]
    words = text.split()
    variants = [text]
    if 3 <= len(words) <= 28:
        for i in range(len(words)):
            variants.append(" ".join(words[:i] + words[i + 1 :]))
    inp = tok(variants, padding=True, truncation=True, max_length=96, return_tensors="pt").to(dev)
    logits = mod(**inp).logits.float().cpu().numpy()
    probs = softmax_np(logits, temp)[:, 1]
    base_p = float(probs[0])
    highlights = []
    if len(variants) > 1:
        impacts = [(words[i], round((base_p - float(probs[i + 1])) * 100.0, 1)) for i in range(len(words))]
        impacts.sort(key=lambda item: item[1], reverse=True)
        highlights = [{"word": w, "impact": imp} for w, imp in impacts[:3] if imp >= 2.0]
    top_words = ", ".join(f"‚{h['word']}‘ (+{h['impact']} %)" for h in highlights)
    summary = f"Auslösewörter: {top_words}" if top_words else ("Deutliches Text-Sarkasmus-Muster." if base_p >= 0.55 else "Wortlaut allein wirkt unauffällig.")
    return {
        "score": round(base_p, 3),
        "is_sarcastic": bool(base_p >= 0.55),
        "highlights": highlights,
        "summary": summary,
    }


@torch.inference_mode()
def predict_text(text: str) -> dict | None:
    """Klassifiziert einen englischen Satz nach wörtlicher Emotion, Text-Kontrast,
    Hyperbel, Weltwissen (LLM) und Rhetorischen Fragen.
    """
    text = text.strip()
    if not text:
        return None
    tb = get_text_bundle()
    if tb is None:
        return None
    p1, p2 = split_into_two_parts(text)
    batch_texts = [text, p1, p2]
    enc = tb["tokenizer"](batch_texts, padding=True, truncation=True, max_length=96, return_tensors="pt").to(tb["device"])
    out = tb["encoder"](**enc, output_hidden_states=True)
    cls_vec = out.hidden_states[-1][:, 0, :].float()
    last4 = torch.stack(out.hidden_states[-4:]).mean(dim=0).float()
    mask = enc.attention_mask.unsqueeze(-1).float()
    mean_pool = (last4 * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    vecs = torch.cat([cls_vec, mean_pool], dim=1).cpu().numpy().astype("float16")  # (N, 1536)
    ft_text_emb = None
    if tb.get("ft_model") is not None:
        ft_mod = tb["ft_model"]
        ft_out = ft_mod.encoder(input_ids=enc.input_ids, attention_mask=enc.attention_mask)
        ft_hidden = ft_out.last_hidden_state
        ft_mask = enc.attention_mask.unsqueeze(-1).float()
        ft_cls = ft_hidden[:, 0, :]
        ft_pooled = (ft_hidden * ft_mask).sum(dim=1) / ft_mask.sum(dim=1).clamp(min=1.0)
        ft_text_emb = ft_pooled[0].float().cpu().numpy().astype("float32")
        ft_trunk = ft_mod.head_trunk(torch.cat([ft_cls, ft_pooled], dim=1))
        ft_logits = ft_mod.emotion_head(ft_trunk)
        ft_vals = torch.tanh(ft_mod.valence_head(ft_trunk)).squeeze(-1)
        all_probs = softmax_np(ft_logits.float().cpu().numpy(), tb["ft_temp"]).astype("float32")
        all_vals = ft_vals.float().cpu().numpy().astype("float32")
    else:
        if tb.get("feature_mode") == "v2":
            emo_vecs = pool_roberta_v2(out.hidden_states, enc.attention_mask).cpu().numpy().astype("float32")
        else:
            emo_vecs = vecs.astype("float32")

        x = torch.from_numpy((emo_vecs - tb["mean"]) / tb["std"]).float()
        logits_list, val_list = [], []
        for head in tb["heads"]:
            l, v = head(x)
            logits_list.append(l.numpy())
            val_list.append(v.numpy())
        mean_logits = np.mean(logits_list, axis=0)  # (3, 4)
        all_probs = softmax_np(mean_logits, tb["temperature"]).astype("float32")  # (3, 4)
        all_vals = np.mean(val_list, axis=0).astype("float32")  # (3,)

    emotions = tb["emotions"]
    prob_dict = {e: float(p) for e, p in zip(emotions, all_probs[0])}
    p1_probs = {e: float(p) for e, p in zip(emotions, all_probs[1])}
    p2_probs = {e: float(p) for e, p in zip(emotions, all_probs[2])}

    contrast_info = None
    if tb.get("contrast") is not None:
        cb = tb["contrast"]
        c_feat = build_contrast_features(
            vecs[0:1], vecs[1:2], vecs[2:3],
            all_probs[0:1], all_vals[0:1],
            all_probs[1:2], all_vals[1:2],
            all_probs[2:3], all_vals[2:3],
        ).astype("float32")
        cx = torch.from_numpy((c_feat - cb["mean"]) / cb["std"]).float()
        c_logits = np.mean([ch(cx).numpy() for ch in cb["heads"]], axis=0)
        c_probs = softmax_np(c_logits, cb["temperature"])[0]
        c_dict = {k: float(v) for k, v in zip(cb["classes"], c_probs)}
        contrast_info = {
            "probs": c_dict,
            "top": max(c_dict, key=c_dict.get),
            "part_1": {"text": p1, "top": max(p1_probs, key=p1_probs.get), "valence": round(float(all_vals[1]), 2)},
            "part_2": {"text": p2, "top": max(p2_probs, key=p2_probs.get), "valence": round(float(all_vals[2]), 2)},
            "valence_jump": round(float(abs(all_vals[1] - all_vals[2])), 2),
        }

    hyp_info = analyze_hyperbole(text)
    if tb.get("hyperbole") is not None:
        h_prob = float(predict_mlp_expert(tb["hyperbole"], vecs[0])[1])
        hyp_info["ml_score"] = round(h_prob, 3)
        hyp_info["hyperbole_score"] = round(float(max(hyp_info["hyperbole_score"], h_prob)), 3)
        hyp_info["is_hyperbolic"] = bool(hyp_info["is_hyperbolic"] or h_prob >= 0.55)
        if h_prob >= 0.75:
            hyp_info["level"] = "extreme"
        elif h_prob >= 0.55 and hyp_info["level"] == "none":
            hyp_info["level"] = "moderate"
            hyp_info["summary"] = f"ML-Hyperbel-Modell erkannt ({int(h_prob * 100)} % Übertreibungs-Stil)."

    cs_info = analyze_commonsense_llm(text)

    rhet_info = {"rhetorical_score": 0.0, "is_rhetorical": False, "summary": ""}
    if tb.get("rhetorical") is not None:
        rhet_in = np.concatenate([vecs[0].astype("float32"), [1.0 if "?" in text else 0.0]]).astype("float32")
        r_prob = float(predict_mlp_expert(tb["rhetorical"], rhet_in)[1])
        rhet_info = {
            "rhetorical_score": round(r_prob, 3),
            "is_rhetorical": bool(r_prob >= 0.55),
            "summary": f"Rhetorische/spöttische Frage ({int(r_prob * 100)} %)." if r_prob >= 0.55 else "",
        }

    txt_sarc_info = predict_text_sarcasm_with_highlights(text)

    return {
        "text": text,
        "probs": prob_dict,
        "top": max(prob_dict, key=prob_dict.get),
        "valence": round(float(all_vals[0]), 3),
        "contrast": contrast_info,
        "hyperbole": hyp_info,
        "commonsense": cs_info,
        "rhetorical": rhet_info,
        "text_sarcasm": txt_sarc_info,
        "text_emb": ft_text_emb,
    }


def extract_needed_features(wave: np.ndarray, needed: set[str], cache: dict[str, np.ndarray]) -> None:
    """Berechnet alle noch fehlenden Merkmale für `wave` und legt sie mit Form (Schichten, Dim) in `cache` ab."""
    if ("hubert" in needed or "hubert_ms" in needed) and ("hubert_ms" not in cache):
        mean, ms = get_encoder("hubert").embed_mean_and_ms(wave)
        cache["hubert"] = mean
        cache["hubert_ms"] = ms
    if ("wav2vec" in needed or "wav2vec_ms" in needed) and ("wav2vec_ms" not in cache):
        mean, ms = get_encoder("wav2vec").embed_mean_and_ms(wave)
        cache["wav2vec"] = mean
        cache["wav2vec_ms"] = ms
    if "audeering" in needed and "audeering" not in cache:
        mod, proc, dev = get_audeering()
        a = embed_audeering(mod, proc, dev, wave)
        cache["audeering"] = a[None, :]  # (1, 2051); letzte 3 Werte sind [arousal, dominance, valence]
    if "prosody" in needed and "prosody" not in cache:
        p = extract_prosody(wave).astype("float16")
        p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
        cache["prosody"] = p[None, :]  # (1, 20)
        cache["prosody_contour"] = extract_prosody_contour(wave, p.astype("float32"))[None, :]  # (1, 6)
    elif "prosody" in needed and "prosody_contour" not in cache:
        cache["prosody_contour"] = extract_prosody_contour(wave, cache["prosody"][0].astype("float32"))[None, :]


def load_prior_stats(features: list[str], exclude_corpora: list[str]) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
    suffix = "_nomeld" if "meld" in exclude_corpora else ""
    candidate = CHECKPOINT_DIR / f"best_{'_'.join(features)}{suffix}.pt"
    if not candidate.exists():
        return None
    raw_ckpt = torch.load(candidate, map_location="cpu", weights_only=False)
    if list(raw_ckpt.get("features", [])) != features:
        return None
    return (
        [np.asarray(m, dtype="float32") for m in raw_ckpt["means"]],
        [np.asarray(s, dtype="float32") for s in raw_ckpt["stds"]],
    )


class LegacyFusionNet(torch.nn.Module):
    def __init__(self, n_layers_list: list[int], widths: list[int], n_classes: int) -> None:
        super().__init__()
        self.layer_logits = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(n)) for n in n_layers_list])
        total = sum(widths)
        self.head = torch.nn.Sequential(
            torch.nn.LayerNorm(total),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(total, 512),
            torch.nn.GELU(),
            torch.nn.Dropout(0.4),
            torch.nn.Linear(512, 256),
            torch.nn.GELU(),
            torch.nn.Dropout(0.4),
            torch.nn.Linear(256, n_classes),
        )

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        mixed = [(x * w.softmax(0)[None, :, None]).sum(1) for x, w in zip(inputs, self.layer_logits)]
        return self.head(torch.cat(mixed, dim=1))


def load_bundle(stem: str) -> dict:
    if stem in bundles:
        return bundles[stem]
    ckpt = torch.load(CHECKPOINT_DIR / f"{stem}.pt", map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError("Kein gültiges Checkpoint-Dict")

    if "states" in ckpt and "features" in ckpt:
        features = list(ckpt["features"])
        Unsupported = [f for f in features if f not in {"hubert_ms", "wav2vec_ms", "audeering", "prosody"}]
        if Unsupported:
            raise ValueError(f"Merkmale in der Demo noch nicht unterstützt: {Unsupported}")
        means = [np.asarray(m, dtype="float32") for m in ckpt["means"]]
        stds = [np.asarray(s, dtype="float32") for s in ckpt["stds"]]
        n_layers = [m.shape[0] for m in means]
        widths = [m.shape[1] for m in means]
        emotions = list(ckpt["emotions"])
        models = []
        for state in ckpt["states"]:
            cls = LegacyFusionNet if "head.0.weight" in state else FusionNet
            m = cls(n_layers, widths, len(emotions))
            m.load_state_dict(state)
            m.eval()
            models.append(m)
        speaker_norm = bool(ckpt.get("speaker_norm", False))
        exclude_corpora = list(ckpt.get("exclude_corpora", []))
        prior = load_prior_stats(features, exclude_corpora) if speaker_norm else None
        bundles[stem] = {
            "kind": "best",
            "features": features,
            "models": models,
            "means": means,
            "stds": stds,
            "prior": prior,
            "temperature": float(ckpt.get("temperature", 1.0)),
            "speaker_norm": speaker_norm,
            "exclude_corpora": exclude_corpora,
            "emotions": emotions,
        }
        return bundles[stem]

    encoder = next((k for k in ENCODERS if k in stem), None)
    state_dict = ckpt.get("state") or ckpt.get("state_dict")
    if encoder is None or state_dict is None:
        raise ValueError(f"Kein unterstütztes MLP-Checkpoint: {stem}")
    mode = ckpt.get("mode", "single")
    mean = np.asarray(ckpt["mean"], dtype="float32")
    std = np.asarray(ckpt["std"], dtype="float32")
    emotions = list(ckpt["emotions"])
    if mode == "mix":
        model = LayerMixMLP(mean.shape[0], mean.shape[1], len(emotions))
    else:
        model = EmotionMLP(mean.shape[0], len(emotions))
    model.load_state_dict(state_dict)
    model.eval()
    bundles[stem] = {
        "kind": "mlp",
        "mode": mode,
        "features": [encoder],
        "encoder": encoder,
        "layer": ckpt.get("layer", "mix"),
        "mean": mean,
        "std": std,
        "model": model,
        "speaker_norm": False,
        "exclude_corpora": [],
        "emotions": emotions,
    }
    return bundles[stem]


def predict_for_clip(bundle: dict, clip_features: dict[str, np.ndarray], all_clips: list[dict]) -> dict[str, float]:
    emotions = bundle["emotions"]
    if bundle["kind"] == "mlp":
        enc = bundle["encoder"]
        emb = clip_features[enc].astype("float32")
        if bundle["mode"] == "mix":
            x = (emb - bundle["mean"]) / bundle["std"]
        else:
            layer = int(bundle["layer"])
            x = (emb[layer] - bundle["mean"]) / bundle["std"]
        with torch.no_grad():
            probs = bundle["model"](torch.from_numpy(x).float().unsqueeze(0)).softmax(dim=1)[0].numpy()
        return {e: float(p) for e, p in zip(emotions, probs)}

    tensors = []
    n_spk = len(all_clips)
    for i, feat_name in enumerate(bundle["features"]):
        x = clip_features[feat_name].astype("float32")
        if bundle["speaker_norm"]:
            stack = np.stack([c["features"][feat_name].astype("float32") for c in all_clips], axis=0)
            spk_mean = stack.mean(axis=0)
            spk_std = stack.std(axis=0) if n_spk > 1 else np.zeros_like(spk_mean)
            if bundle["prior"] is not None:
                mu0, sd0 = bundle["prior"][0][i], bundle["prior"][1][i]
                mean_eff = (n_spk * spk_mean + PRIOR_WEIGHT_MEAN * mu0) / (n_spk + PRIOR_WEIGHT_MEAN)
                std_eff = ((n_spk - 1) * spk_std + PRIOR_WEIGHT_STD * sd0) / max(n_spk - 1 + PRIOR_WEIGHT_STD, 1e-5) + 1e-5
            else:
                mean_eff = spk_mean if n_spk > 1 else np.zeros_like(spk_mean)
                std_eff = (spk_std + 1e-5) if n_spk > 1 else np.ones_like(spk_mean)
            x = ((x - mean_eff) / std_eff).astype("float16").astype("float32")

        x = ((x - bundle["means"][i]) / bundle["stds"][i]).astype("float16").astype("float32")
        tensors.append(torch.from_numpy(x).unsqueeze(0))

    with torch.no_grad():
        logits = np.mean([m(tensors).numpy() for m in bundle["models"]], axis=0)
    probs = softmax_np(logits, bundle["temperature"])[0]
    return {e: float(p) for e, p in zip(emotions, probs)}


def extract_voice_vad(clip_features: dict[str, np.ndarray], voice_probs: dict[str, float]) -> dict[str, float]:
    """Berechnet Stimm-Valenz (-1..+1), Arousal (0..1) und Dominanz (0..1)."""
    emo_val = voice_probs.get("joy", 0.0) - voice_probs.get("anger", 0.0) - voice_probs.get("sadness", 0.0)
    if "audeering" in clip_features:
        vad = clip_features["audeering"][0, -3:].astype("float32")
        arousal = float(np.clip(vad[0], 0.0, 1.0))
        dominance = float(np.clip(vad[1], 0.0, 1.0))
        aud_val = float(np.clip(vad[2], 0.0, 1.0)) * 2.0 - 1.0
        valence = 0.65 * emo_val + 0.35 * aud_val
    else:
        arousal = dominance = 0.5
        valence = emo_val
    return {
        "valence": round(float(np.clip(valence, -1.0, 1.0)), 3),
        "arousal": round(arousal, 3),
        "dominance": round(dominance, 3),
    }


def analyze_discrepancy(
    voice_top: str,
    voice_probs: dict[str, float],
    voice_vad: dict[str, float],
    text_res: dict | None,
    prosody_style: dict | None = None,
    prosody_vec: np.ndarray | None = None,
    feat_cache: dict | None = None,
) -> dict | None:
    """Vergleicht Stimm-Emotion/Valenz mit wörtlicher Text-Emotion/Valenz und fusioniert
    alle Experten (Akustische Diskrepanz, Deadpan/Prosodie, Hyperbel, Situations-Widerspruch, Text-Bruch)
    zu einem transparenten Sarkasmus-Indikator."""
    if text_res is None:
        return None
    v_val = voice_vad["valence"]
    t_val = text_res["valence"]
    gap = round(t_val - v_val, 3)  # positiv = Text positiver als Stimme
    abs_gap = abs(gap)
    t_top = text_res["top"]

    reasons = []
    signals = []
    irony_score = 0.05  # Basiswahrscheinlichkeit

    # 1. Text-interner Stimmungs-Bruch (aus text_contrast.pt)
    c_info = text_res.get("contrast")
    has_text_contrast = bool(c_info is not None and c_info["top"] == "contrast" and c_info["probs"].get("contrast", 0.0) >= 0.55)
    c_pct = int(round(c_info["probs"].get("contrast", 0.0) * 100)) if c_info else 0

    if has_text_contrast:
        p1 = c_info["part_1"]
        p2 = c_info["part_2"]
        signals.append("text_contrast")
        reasons.append(
            f"Innerer Text-Bruch ({c_pct} % Kontrast): '{p1['text']}' ({p1['top']}, {p1['valence']:+.2f}) ➜ '{p2['text']}' ({p2['top']}, {p2['valence']:+.2f}), Valenz-Sprung Δ={c_info['valence_jump']:.2f}."
        )
        irony_score += 0.22 * (c_pct / 100.0)

    # 2. Akustische Diskrepanz (Stimme vs. Text)
    has_acoustic_mismatch = False
    if t_val >= 0.15 and v_val <= -0.15:
        has_acoustic_mismatch = True
        signals.append("acoustic_clash")
        intensity = min(1.0, (t_val - v_val) / 1.1)
        irony_score += 0.42 * intensity
        reasons.append(
            f"Akustische Diskrepanz (Sarkasmus): Wortlaut ist positiv ({t_top}, Valenz {t_val:+.2f}), Tonfall klingt aber negativ ({voice_top}, Stimm-Valenz {v_val:+.2f})."
        )
    elif t_val <= -0.15 and v_val >= 0.20:
        has_acoustic_mismatch = True
        signals.append("acoustic_clash")
        irony_score += 0.35
        reasons.append(
            f"Spöttische/Invertierte Diskrepanz: Wortlaut ist negativ ({t_top}, Valenz {t_val:+.2f}), Tonfall klingt aber fröhlich/erheitert ({voice_top}, Stimm-Valenz {v_val:+.2f})."
        )
    elif voice_top != t_top and abs_gap >= 0.45:
        signals.append("valence_gap")
        irony_score += 0.18
        reasons.append(
            f"Gegenläufige Valenz: Wortlaut ({t_top}, Valenz {t_val:+.2f}) vs. Tonfall ({voice_top}, Stimm-Valenz {v_val:+.2f})."
        )

    # 3. Prosodie-Stil-Experte (Deadpan / Theatralisch)
    deadpan_score = float(prosody_style.get("deadpan_score", 0.0)) if prosody_style else 0.0
    theatrical_score = float(prosody_style.get("theatrical_score", 0.0)) if prosody_style else 0.0
    style = prosody_style.get("style", "natural") if prosody_style else "natural"

    if style == "deadpan" and deadpan_score >= 0.45:
        signals.append("deadpan")
        if t_val >= 0.10 or (text_res.get("hyperbole") and text_res["hyperbole"].get("is_hyperbolic")) or (text_res.get("commonsense") and text_res["commonsense"].get("is_clash")):
            irony_score += 0.28 * deadpan_score
            reasons.append(
                f"Deadpan-Vortrag ({int(deadpan_score * 100)} % Monotonie): Flache Tonhöhe und unbewegte Stimme bei positiver/geladener Aussage."
            )
        else:
            irony_score += 0.10 * deadpan_score
            reasons.append(
                f"Deadpan-Stimme ({int(deadpan_score * 100)} % Monotonie): Ungewöhnlich flache Tonhöhen- und Lautstärke-Varianz."
            )
    elif style == "theatrical" and theatrical_score >= 0.50:
        signals.append("theatrical")
        irony_score += 0.22 * theatrical_score
        reasons.append(
            f"Theatralischer Singsang ({int(theatrical_score * 100)} %): Übertriebene Tonhöhensprünge und gedehnte Silben."
        )

    # 4. Übertreibungs-Experte (Hyperbel: Regel + ML)
    hyp = text_res.get("hyperbole")
    if hyp and hyp.get("is_hyperbolic"):
        signals.append("hyperbole")
        h_score = float(hyp.get("hyperbole_score", 0.0))
        markers_list = hyp.get("markers", [])[:3]
        markers_str = ", ".join(f"'{m}'" for m in markers_list)
        if has_acoustic_mismatch or deadpan_score >= 0.40 or (text_res.get("commonsense") and text_res["commonsense"].get("is_clash")):
            irony_score += 0.28 * h_score
        else:
            irony_score += 0.12 * h_score
        if markers_str:
            reasons.append(f"Sprachliche Übertreibung ({hyp['level']}): Verstärker {markers_str} betonen die Aussage extrem.")
        else:
            reasons.append(f"Sprachliche Übertreibung ({hyp['level']}, {int(h_score * 100)} % ML-Score).")

    # 5. Situations-Inkongruenz (Common Sense: Regel + ML)
    cs = text_res.get("commonsense")
    if cs and cs.get("is_clash"):
        signals.append("commonsense_clash")
        cs_score = float(cs.get("clash_score", 0.0))
        sit = ", ".join(f"'{s}'" for s in cs.get("situations", [])[:2])
        att = ", ".join(f"'{a}'" for a in cs.get("positive_attitudes", [])[:2])
        irony_score += 0.38 * cs_score
        if sit and att:
            reasons.append(f"Alltags-Widerspruch (Common Sense): Unangenehmes Ereignis ({sit}) kombiniert mit positiver Wertung ({att}).")
        else:
            reasons.append(f"Alltags-Widerspruch (ML-Inkongruenz: {int(cs_score * 100)} %).")

    # 6. Rhetorische Frage
    rh = text_res.get("rhetorical") or {}
    rhet_score = float(rh.get("rhetorical_score", 0.0))
    if rh.get("is_rhetorical"):
        signals.append("rhetorical")
        irony_score += 0.25 * rhet_score
        reasons.append(rh["summary"])

    # 7. Zeitlicher Stimmverlauf (1. Satzhälfte vs. 2. Satzhälfte)
    contour_arr = (
        feat_cache["prosody_contour"][0].astype("float32")
        if (feat_cache and "prosody_contour" in feat_cache)
        else np.zeros(6, dtype="float32")
    )
    if contour_arr[0] < -18.0 and contour_arr[1] < -5.0:
        signals.append("prosody_contour_drop")
        irony_score += 0.12
        reasons.append("Stimmverlauf kippt im Satz (lebhafter Einstieg → flacher/tiefer Abfall am Satzende).")

    # 8. Basis-Vektor (33 explizite Experten + Stimmverlauf) + Säule 2 (Vokaler Sarkasmus) + Transparente 3-Säulen-Fusion
    nat_score = float(prosody_style.get("natural_score", 1.0)) if prosody_style else 1.0
    h_val = float(hyp.get("hyperbole_score", 0.0)) if hyp else 0.0
    cs_val = float(cs.get("clash_score", 0.0)) if cs else 0.0
    c_prob_f = (c_info["probs"].get("contrast", 0.0) if c_info else 0.0)
    v_jump_f = (c_info["valence_jump"] if c_info else 0.0)
    p_arr = prosody_vec[0].astype("float32") if prosody_vec is not None else np.zeros(20, dtype="float32")
    speaking_rate, hnr_mean, jitter, shimmer = float(p_arr[15]), float(p_arr[16]), float(p_arr[18]), float(p_arr[19])
    base_33 = np.array([
        voice_probs.get("anger", 0.0), voice_probs.get("joy", 0.0),
        voice_probs.get("neutral", 0.0), voice_probs.get("sadness", 0.0),
        voice_vad.get("arousal", 0.5), voice_vad.get("dominance", 0.5), voice_vad.get("valence", 0.0),
        text_res["probs"].get("anger", 0.0), text_res["probs"].get("joy", 0.0),
        text_res["probs"].get("neutral", 0.0), text_res["probs"].get("sadness", 0.0),
        t_val,
        c_prob_f, v_jump_f,
        deadpan_score, nat_score, theatrical_score,
        h_val, cs_val, rhet_score,
        speaking_rate, hnr_mean, jitter, shimmer,
        gap, abs_gap, h_val * deadpan_score,
        *[float(v) for v in contour_arr],
    ], dtype="float32")

    aud_emb = feat_cache["audeering"][0, :1024].astype("float32") if (feat_cache and "audeering" in feat_cache) else np.zeros(1024, dtype="float32")
    txt_emb = text_res.get("text_emb")
    txt_emb_arr = np.asarray(txt_emb, dtype="float32") if txt_emb is not None else np.zeros(1024, dtype="float32")
    full_2081 = np.concatenate([base_33, aud_emb, txt_emb_arr])

    # Säule 2: Vokaler Sarkasmus-Indikator (Audio-Only)
    voc_exp = get_vocal_sarcasm_expert()
    vocal_sarc_info = None
    if voc_exp is not None:
        voc_in = np.concatenate([base_33[VOCAL_EXPLICIT_COLS], aud_emb]).astype("float32")
        p_voc = float(predict_mlp_expert(voc_exp, voc_in)[1])
        vocal_sarc_info = {
            "score": round(p_voc, 3),
            "is_sarcastic": bool(p_voc >= 0.55),
            "summary": f"Vokaler Tonfall wirkt spöttisch/auffällig ({int(p_voc * 100)} %)." if p_voc >= 0.55 else f"Stimmklang allein wirkt eher neutral ({int(p_voc * 100)} %).",
        }

    # Säule 1: Text-Sarkasmus-Experte (~97k 2-Stufen)
    txt_sarc_info = text_res.get("text_sarcasm")
    if txt_sarc_info and txt_sarc_info.get("is_sarcastic"):
        signals.append("text_sarcasm")
        irony_score += 0.30 * float(txt_sarc_info["score"])
        if txt_sarc_info.get("highlights"):
            reasons.append(f"Text-Sarkasmus ({int(txt_sarc_info['score'] * 100)} %, {txt_sarc_info['summary']}).")

    # Bevorzugt die neue transparente 3-Säulen-Late-Fusion (33 erklärbare Signale, 0 Blackbox-Embeddings!)
    pillar3_mlp = get_3pillar_meta()
    meta_mlp_prob = None
    shap_contribs = []
    if pillar3_mlp is not None and txt_sarc_info is not None and vocal_sarc_info is not None:
        vec_3p = build_3pillar_matrix(
            full_2081.reshape(1, -1),
            np.array([txt_sarc_info["score"]], dtype="float32"),
            np.array([vocal_sarc_info["score"]], dtype="float32"),
        )[0]
        meta_mlp_prob = float(predict_mlp_expert(pillar3_mlp, vec_3p)[1])
        shap_contribs = explain_sarcasm_shap(pillar3_mlp, vec_3p, groups=SHAP_GROUPS_3PILLAR)
        final_prob = float(np.clip(0.65 * meta_mlp_prob + 0.35 * np.clip(irony_score, 0.0, 0.99), 0.0, 0.99))
    else:
        meta_mlp = get_sarcasm_meta()
        if meta_mlp is not None:
            meta_vec = full_2081 if meta_mlp["mean"].shape[0] > 64 else base_33
            if len(meta_vec) == meta_mlp["mean"].shape[0]:
                meta_mlp_prob = float(predict_mlp_expert(meta_mlp, meta_vec)[1])
                shap_contribs = explain_sarcasm_shap(meta_mlp, meta_vec)
                final_prob = float(np.clip(0.50 * meta_mlp_prob + 0.50 * np.clip(irony_score, 0.0, 0.99), 0.0, 0.99))
            else:
                final_prob = float(np.clip(irony_score, 0.0, 0.99))
        else:
            final_prob = float(np.clip(irony_score, 0.0, 0.99))

    final_pct = int(round(final_prob * 100))

    if final_pct >= 60:
        level = "high"
    elif final_pct >= 30:
        level = "medium"
    else:
        level = "low"

    if not reasons:
        summary = f"Stimme ({voice_top}, Valenz {v_val:+.2f}) und Text ({t_top}, Valenz {t_val:+.2f}) sind konsistent."
    else:
        summary = " ".join(reasons)

    return {
        "level": level,
        "irony_prob": final_pct,
        "signals": signals,
        "valence_gap": gap,
        "voice_valence": v_val,
        "text_valence": t_val,
        "has_text_contrast": has_text_contrast,
        "contrast_prob": c_pct,
        "prosody_style": prosody_style,
        "hyperbole": hyp,
        "commonsense": cs,
        "text_sarcasm": txt_sarc_info,
        "vocal_sarcasm": vocal_sarc_info,
        "shap": shap_contribs,
        "summary": summary,
    }


def available_models() -> list[dict]:
    models = []
    paths = sorted(CHECKPOINT_DIR.glob("best_*.pt")) + sorted(CHECKPOINT_DIR.glob("mlp_*.pt"))
    for path in paths:
        stem = path.stem
        if stem == "best_hubert_test" or "preprocessed" in stem:
            continue
        try:
            b = load_bundle(stem)
        except Exception as error:
            print(f"Überspringe {path.name}: {error}")
            continue
        models.append({
            "id": stem,
            "kind": b["kind"],
            "features": b["features"],
            "speaker_norm": b["speaker_norm"],
            "nomeld": "meld" in b["exclude_corpora"] or "_nomeld" in stem,
            "temperature": round(b.get("temperature", 1.0), 2),
            "emotions": b["emotions"],
        })
    top_order = [
        "best_hubert_ms_wav2vec_ms_audeering_prosody_nomeld_spknorm",
        "best_hubert_ms_wav2vec_ms_prosody_nomeld_spknorm",
        "best_hubert_ms_wav2vec_ms_audeering_prosody_nomeld",
        "best_hubert_ms_wav2vec_ms_prosody_nomeld",
    ]
    models.sort(
        key=lambda m: (
            top_order.index(m["id"]) if m["id"] in top_order else (10 if m["id"].startswith("best_") else 20),
            m["id"],
        )
    )
    return models


def evaluate_history(bundle: dict) -> list[dict]:
    history = []
    for clip in speaker_clips:
        probs = predict_for_clip(bundle, clip["features"], speaker_clips)
        top = max(probs, key=probs.get)
        vad = extract_voice_vad(clip["features"], probs)
        text_res = clip.get("text_result")
        prosody_vec = clip["features"].get("prosody")
        prosody_style = analyze_prosody_style(prosody_vec) if prosody_vec is not None else None
        p_exp = get_prosody_expert()
        if prosody_style is not None and p_exp is not None and "audeering" in clip["features"]:
            p_in = np.concatenate([prosody_vec[0].astype("float32"), clip["features"]["audeering"][0, -3:].astype("float32")])
            ps_probs = predict_mlp_expert(p_exp, p_in)  # [deadpan, natural, theatrical]
            styles = p_exp["classes"]
            prosody_style["deadpan_score"] = round(float(ps_probs[0]), 3)
            prosody_style["natural_score"] = round(float(ps_probs[1]), 3)
            prosody_style["theatrical_score"] = round(float(ps_probs[2]), 3)
            prosody_style["style"] = styles[int(np.argmax(ps_probs))]
        disc = analyze_discrepancy(top, probs, vad, text_res, prosody_style, prosody_vec, clip["features"])
        clean_text_res = {k: v for k, v in text_res.items() if k != "text_emb"} if text_res else None
        history.append({
            "id": clip["id"],
            "name": clip["name"],
            "transcript": clip.get("transcript", ""),
            "calibration": bool(clip.get("calibration", False)),
            "seconds": clip["seconds"],
            "probs": probs,
            "top": top,
            "voice_vad": vad,
            "prosody_style": prosody_style,
            "text_result": clean_text_res,
            "discrepancy": disc,
        })
    return history


@app.get("/")
def index():
    return send_from_directory(Path(__file__).parent, "index.html")


@app.get("/favicon.ico")
def favicon():
    return "", 204


@app.get("/api/models")
def list_models():
    return jsonify(
        models=available_models(),
        speaker_clips=len(speaker_clips),
        has_text_model=(CHECKPOINT_DIR / "text_emotion.pt").exists(),
    )


@app.post("/api/speaker/reset")
def reset_speaker():
    with infer_lock:
        speaker_clips.clear()
    return jsonify(speaker_clips=0, history=[])


@app.post("/api/speaker/delete/<int:clip_id>")
def delete_clip(clip_id: int):
    stem = request.args.get("model", "")
    with infer_lock:
        speaker_clips[:] = [c for c in speaker_clips if c["id"] != clip_id]
        history = []
        if stem and (CHECKPOINT_DIR / f"{stem}.pt").exists():
            bundle = load_bundle(stem)
            needed = set(bundle["features"]) | {"hubert_ms", "wav2vec_ms", "audeering", "prosody"}
            for c in speaker_clips:
                extract_needed_features(c["wave"], needed, c["features"])
            history = evaluate_history(bundle)
    return jsonify(speaker_clips=len(speaker_clips), history=history)


@app.post("/api/text_only")
def classify_text_only():
    """Erlaubt das direkte Testen eines englischen Satzes im Text-Emotions- & Valenz-Modell."""
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return jsonify(error="Bitte gib einen englischen Satz ein."), 400
    with infer_lock:
        res = predict_text(text)
    if res is None:
        return jsonify(error="Text-Modell (checkpoints/text_emotion.pt) nicht gefunden."), 404
    return jsonify({k: v for k, v in res.items() if k != "text_emb"})


@app.post("/api/reclassify")
def reclassify():
    stem = request.args.get("model", "")
    if not (CHECKPOINT_DIR / f"{stem}.pt").exists():
        return jsonify(error=f"Unbekanntes Modell: {stem!r}"), 400
    try:
        start = time.perf_counter()
        with infer_lock:
            bundle = load_bundle(stem)
            needed = set(bundle["features"]) | {"hubert_ms", "wav2vec_ms", "audeering", "prosody"}
            for clip in speaker_clips:
                extract_needed_features(clip["wave"], needed, clip["features"])
            history = evaluate_history(bundle)
        elapsed = time.perf_counter() - start
    except Exception as error:
        return jsonify(error=f"{type(error).__name__}: {error}"), 500

    if not history:
        return jsonify(speaker_clips=0, history=[], compute_seconds=round(elapsed, 2))
    latest = history[-1]
    return jsonify(
        probs=latest["probs"],
        top=latest["top"],
        seconds=latest["seconds"],
        compute_seconds=round(elapsed, 2),
        speaker_clips=len(speaker_clips),
        history=history,
    )


@app.post("/api/classify")
def classify():
    global next_clip_id
    stem = request.args.get("model", "")
    user_text = request.args.get("name", "").strip()
    is_calib = request.args.get("calibration", "").lower() in ("1", "true")
    if not (CHECKPOINT_DIR / f"{stem}.pt").exists():
        return jsonify(error=f"Unbekanntes Modell: {stem!r}"), 400
    body = request.get_data()
    if not body:
        return jsonify(error="Keine Audiodaten empfangen"), 400

    try:
        bundle = load_bundle(stem)
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            tmp.write(body)
            tmp.flush()
            wave = load_audio(Path(tmp.name))
        seconds = len(wave) / SAMPLE_RATE
        if not MIN_SECONDS <= seconds <= MAX_SECONDS:
            return jsonify(
                error=f"Aufnahme ist {seconds:.1f} s lang, erlaubt sind {MIN_SECONDS} bis {MAX_SECONDS:.0f} s"
            ), 400

        start = time.perf_counter()
        with infer_lock:
            needed = set(bundle["features"]) | {"hubert_ms", "wav2vec_ms", "audeering", "prosody"}
            feat_cache: dict[str, np.ndarray] = {}
            extract_needed_features(wave, needed, feat_cache)

            # Falls der Nutzer keinen Satz eingetippt hat, per Whisper automatisch transkribieren
            transcript = user_text
            if not transcript:
                try:
                    transcript = transcribe_english(wave)
                except Exception as e:
                    print(f"Whisper-Hinweis: {e}")
                    transcript = ""

            text_res = None if is_calib else (predict_text(transcript) if transcript else None)
            display_name = transcript if transcript else f"Aussage #{next_clip_id}"

            clip_entry = {
                "id": next_clip_id,
                "name": display_name,
                "transcript": transcript,
                "calibration": is_calib,
                "text_result": text_res,
                "seconds": round(seconds, 2),
                "wave": wave,
                "features": feat_cache,
            }
            next_clip_id += 1
            speaker_clips.append(clip_entry)
            history = evaluate_history(bundle)
        elapsed = time.perf_counter() - start
    except Exception as error:
        return jsonify(error=f"{type(error).__name__}: {error}"), 500

    latest = history[-1]
    return jsonify(
        probs=latest["probs"],
        top=latest["top"],
        seconds=latest["seconds"],
        compute_seconds=round(elapsed, 2),
        speaker_clips=len(speaker_clips),
        history=history,
    )


def warmup_models_background() -> None:
    """Lädt die großen Encoder direkt nach Serverstart im Hintergrund vor."""
    with infer_lock:
        for key in ENCODERS:
            get_encoder(key)
        get_audeering()
        get_text_bundle()
        get_text_sarcasm_model()
        get_llm_commonsense()
        get_prosody_expert()
        get_vocal_sarcasm_expert()
        get_3pillar_meta()
        get_sarcasm_meta()
    print("✓ Alle Stimm-, Text- & 3-Säulen-Sarkasmus-Modelle im RAM bereit!", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--preload", action="store_true", help="Alle Audio- und Text-Encoder synchron vor Start laden")
    args = parser.parse_args()

    if args.preload:
        warmup_models_background()
        get_whisper()
    else:
        threading.Thread(target=warmup_models_background, daemon=True).start()
    print(f"\nDemo läuft auf http://127.0.0.1:{args.port}\n")
    app.run(host="127.0.0.1", port=args.port, threaded=True)
