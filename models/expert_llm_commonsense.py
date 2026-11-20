"""Experte 6 (Upgrade): Weltwissen- & Common-Sense-Detektor via kleinem lokalem LLM
(`Qwen/Qwen2.5-1.5B-Instruct` in float16 auf mps/cuda, ~3 GB VRAM/RAM).

Ersetzt das bisherige regel-/Muster-basierte `text_incongruity.pt`-MLP durch echtes
Weltwissen, Erkennung von Untertreibungen (Litotes) und situationsbedingter Ironie.
"""

import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))

from expert_commonsense import analyze_commonsense as fallback_commonsense  # noqa: E402

LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

_llm_pair: tuple | None = None


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_llm_commonsense():
    """Lädt Qwen2.5-1.5B-Instruct einmalig in float16 (aus Cache, falls vorhanden)."""
    global _llm_pair
    if _llm_pair is not None:
        return _llm_pair
    dev = _pick_device()
    dtype = torch.float16 if dev in ("cuda", "mps") else torch.float32
    print(f"Lade Weltwissen-LLM {LLM_NAME} auf {dev} …", flush=True)
    try:
        tok = AutoTokenizer.from_pretrained(LLM_NAME, local_files_only=True)
        mod = AutoModelForCausalLM.from_pretrained(LLM_NAME, torch_dtype=dtype, local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(LLM_NAME)
        mod = AutoModelForCausalLM.from_pretrained(LLM_NAME, torch_dtype=dtype)
    mod = mod.to(dev).eval()
    _llm_pair = (tok, mod, dev)
    return _llm_pair


_SYS_MSG = (
    "You are a common-sense & situational irony detector.\n"
    "Step 1 (REALITY): In <=12 words, state whether the event/action in the sentence (and context) is genuinely good, harmful/risky/bad, or neutral in the real world.\n"
    "Step 2 (VERDICT): IRONIC if the speaker praises/agrees with a bad/risky/harmful thing or downplays a disaster; LITERAL if sincere joy, sincere complaint, or neutral.\n"
    "Step 3 (SCORE): 0.00-1.00.\n"
    "Step 4 (REASON): 1 short German sentence (max 15 words).\n"
    "Output ONLY those 4 lines."
)

_FEW_SHOT = [
    {"role": "system", "content": _SYS_MSG},
    {"role": "user", "content": 'Sentence: "Great, my laptop crashed right before the deadline."'},
    {"role": "assistant", "content": "REALITY: A laptop crash before a deadline is a bad mishap.\nVERDICT: IRONIC\nSCORE: 0.92\nREASON: Lobt einen offensichtlichen Absturz kurz vor der Frist."},
    {"role": "user", "content": 'Sentence: "I won the prize and I am so happy!"'},
    {"role": "assistant", "content": "REALITY: Winning a prize is genuinely good.\nVERDICT: LITERAL\nSCORE: 0.05\nREASON: Aufrichtige Freude ueber ein positives Ereignis."},
    {"role": "user", "content": 'Previous context: "Should we walk into the hurricane without a coat?"\nSentence: "Sure, that sounds like a fantastic plan."'},
    {"role": "assistant", "content": "REALITY: Walking into a hurricane without protection is dangerous and foolish.\nVERDICT: IRONIC\nSCORE: 0.95\nREASON: Stimmt einer offensichtlich gefaehrlichen Idee scheinbar begeistert zu."},
    {"role": "user", "content": 'Sentence: "My flight was cancelled and I am furious."'},
    {"role": "assistant", "content": "REALITY: A cancelled flight is frustrating and bad.\nVERDICT: LITERAL\nSCORE: 0.05\nREASON: Aufrichtige Beschwerde ohne Widerspruch zur Situation."},
]


def _build_commonsense_prompt(tok, text: str, prev_text: str | None = None) -> str:
    ctx_line = f'Previous context: "{prev_text}"\n' if prev_text else ""
    messages = [*_FEW_SHOT, {"role": "user", "content": f'{ctx_line}Sentence: "{text}"'}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _parse_commonsense_reply(reply: str, fallback_score: float) -> tuple[float, str]:
    verdict_m = re.search(r"VERDICT:\s*(LITERAL|IRONIC)", reply, re.IGNORECASE)
    score_m = re.search(r"SCORE:\s*([01](?:\.\d+)?)", reply, re.IGNORECASE)
    reason_m = re.search(r"REASON:\s*(.+)", reply, re.IGNORECASE)

    score = float(score_m.group(1)) if score_m else fallback_score
    if verdict_m:
        lbl = verdict_m.group(1).upper()
        if lbl == "LITERAL" and score > 0.35:
            score = 0.10
        elif lbl == "IRONIC" and score < 0.65:
            score = 0.85
    score = max(0.0, min(1.0, score))
    reason = reason_m.group(1).strip() if reason_m else reply
    return score, reason


@torch.inference_mode()
def analyze_commonsense_llm(text: str, prev_text: str | None = None) -> dict:
    """Prüft einen Satz (optional mit Vorkontext) per LLM auf Weltwissens-/Situations-Widerspruch."""
    base = fallback_commonsense(text)
    try:
        tok, mod, dev = get_llm_commonsense()
    except Exception as e:
        base["summary"] = f"{base['summary']} (LLM-Fallback: {e})"
        return base

    chat_text = _build_commonsense_prompt(tok, text, prev_text)
    inputs = tok([chat_text], return_tensors="pt").to(dev)

    out_ids = mod.generate(
        **inputs,
        max_new_tokens=72,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
    gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
    reply = tok.decode(gen_ids, skip_special_tokens=True).strip()
    score, reason = _parse_commonsense_reply(reply, base["clash_score"])

    return {
        "clash_score": round(score, 3),
        "is_clash": bool(score >= 0.55),
        "situations": base.get("situations", []),
        "positive_attitudes": base.get("positive_attitudes", []),
        "llm_score": round(score, 3),
        "summary": reason if reason else base["summary"],
    }


@torch.inference_mode()
def analyze_commonsense_llm_batch(
    items: list[tuple[str, str | None]],
    batch_size: int = 16,
    progress_cb=None,
) -> list[float]:
    """Berechnet Common-Sense-LLM-Scores im Batch (z. B. für Offline-Meta-Training)."""
    tok, mod, dev = get_llm_commonsense()
    orig_padding = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    scores: list[float] = []
    try:
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            prompts = [_build_commonsense_prompt(tok, t, c) for t, c in batch]
            inputs = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(dev)
            out_ids = mod.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            prompt_len = inputs["input_ids"].shape[1]
            for i, (t, _) in enumerate(batch):
                reply = tok.decode(out_ids[i][prompt_len:], skip_special_tokens=True).strip()
                fb = fallback_commonsense(t)["clash_score"]
                s, _ = _parse_commonsense_reply(reply, fb)
                scores.append(round(s, 3))
            if progress_cb is not None:
                progress_cb(min(start + len(batch), len(items)), len(items))
    finally:
        tok.padding_side = orig_padding
    return scores
