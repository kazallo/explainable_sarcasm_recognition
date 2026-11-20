"""Baut data/text_contrast.csv für das Text-Kontrarietäts-Modell (Widersprüche / Stimmungs-Brüche im Text).

Wichtige Design-Entscheidung (passend zur modularen Architektur):
  - Wenn ein Satz wörtlich rein positiv ist ("Well, that was a great start to my morning!") und nur
    durch einen wütenden Tonfall ironisch wird, ist der Text IN SICH konsistent (`consistent = 0`).
    Diesen Fall erkennt später der Vergleich Stimme vs. Text!
  - Das **Text-Kontrarietäts-Modell** ist ausschließlich dafür zuständig, zu erkennen, ob **innerhalb
    des Textes selbst** zwei gegensätzliche Stimmungen aufeinanderprallen (`contrast = 1`), z. B.:
      * "Oh great, my train just got cancelled again!" (Anfang positiv, Ende negativ)
      * "I just love waiting in traffic for two hours." (positives Verb + negatives Ereignis)
      * "Seeing people walking with crutches makes me really excited." (negatives Bild + positive Freude)

Datenbasis (strikt nach train / val / test getrennt, 0 % Data Leakage):
  Aus allen 4 bereinigten Text-Korpora (`carer`, `dailydialog`, `emocontext`, `goemotions`) sowie
  aus mehrteiligen SemEval-Sätzen (`semeval`) werden echte Sätze und Satzteil-Kombinationen gebildet:
    - `contrast (1)`:
        1. Zwei-Teilsatz-Kontrast: positiver Teilsatz (`joy`) + negativer Teilsatz (`anger`/`sadness`)
           oder umgekehrt (`neg + pos`), mit natürlichen Übergängen oder Satzzeichen.
        2. Haltungs-/Bewertungs-Kontrast: positiver Rahmen ("I just love how...", "What a pleasure to...",
           "Thank goodness...") + negatives Ereignis (`anger`/`sadness`).
    - `consistent (0)` (inkl. harter Gegenproben, damit das Modell nicht auf Einzelwörter wie "love" hereinfällt):
        1. Einzelne durchgehend positive (`joy`), negative (`anger`/`sadness`) oder neutrale Originalsätze.
        2. Zwei gleichgerichtete Teilsätze (`joy + joy`, `neg + neg`, `neutral + neutral`, `joy + neutral`).
        3. Kontrafaktische Gegenprobe: positiver Rahmen + positives Ereignis ("I just love how..." + `joy`)
           und negativer Rahmen + negatives Ereignis ("I really hate how..." + `anger`/`sadness`).

Aufruf: uv run data_preprocessing/build_text_contrast_csv.py
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

HASHTAG_RE = re.compile(r"#\w+", flags=re.IGNORECASE)
HANDLE_RE = re.compile(r"@\w+")
URL_RE = re.compile(r"https?://\S+|www\.\S+|\[link\]|<url>", flags=re.IGNORECASE)

CONTRAST_PIVOT_RE = re.compile(
    r"(?:,\s*|\s+)\b(but|however|yet|although|even\s+though|though|whereas|while|until|unless|except|instead|unfortunately)\b\s+",
    flags=re.IGNORECASE,
)
SECONDARY_PIVOT_RE = re.compile(
    r"\s+\b(because|when|after|before|since|that|how|where|if|to\s+\w+|for\s+\w+ing|about\s+\w+ing)\b\s+",
    flags=re.IGNORECASE,
)


def clean_spoken_text(text: str) -> str:
    text = URL_RE.sub(" ", str(text))
    text = HANDLE_RE.sub(" ", text)
    text = HASHTAG_RE.sub(" ", text)
    text = text.replace("|", " ").replace("&amp;", " and ").replace("&quot;", '"')
    text = re.sub(r"[^\x20-\x7E]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _pick_closest_to_mid(candidates: list[tuple[int, int]], text: str, min_words: int = 2) -> tuple[str, str] | None:
    """Wählt aus (split_pos, text_len) den Split am nächsten zur Satzmitte, bei dem beide Seiten >= min_words haben."""
    mid = len(text) / 2.0
    best_pair = None
    best_dist = 1e9
    for pos in candidates:
        p1 = text[:pos].strip()
        p2 = text[pos:].strip()
        if len(p1.split()) >= min_words and len(p2.split()) >= min_words:
            dist = abs(pos - mid)
            if dist < best_dist:
                best_dist = dist
                best_pair = (p1, p2)
    return best_pair


def split_into_two_parts(text: str) -> tuple[str, str]:
    """Teilt einen Satz intelligent am echten Stimmungs-Umbruch in (part_1, part_2):
      1. Starke Kontrast-Konjunktionen (but, however, until, although, yet, ...)
      2. Eindeutige Satzzeichen (. ! ? ; : – —) oder Komma bei >= 3 Wörtern pro Seite
      3. Sekundäre Konjunktionen (because, when, after, that, how, ...)
      4. Fallback: Wortmitte
    """
    text = text.strip()
    words = text.split()
    if len(words) < 4:
        half = max(1, len(words) // 2)
        return " ".join(words[:half]) or text, " ".join(words[half:]) or text

    # 1. Echte Kontrast-Konjunktionen haben immer Vorrang (trennt vor dem Konjunktionswort)
    c_positions = []
    for m in CONTRAST_PIVOT_RE.finditer(text):
        # Trennstelle direkt vor dem Schlüsselwort (Komma bleibt am Ende von Teil 1)
        c_positions.append(m.start(1))
    pair = _pick_closest_to_mid(c_positions, text, min_words=2)
    if pair is not None:
        return pair

    # 2. Starke Satzzeichen (. ! ? ; : – —)
    strong_punct = [m.end() for m in re.finditer(r"[.!?;:–—]+(\s+)", text)]
    pair = _pick_closest_to_mid(strong_punct, text, min_words=2)
    if pair is not None:
        return pair

    # 2b. Komma nur, wenn beide Hälften echte Teilsätze sind (>= 3 Wörter, verhindert Split nach "Oh great,")
    comma_pos = [m.end() for m in re.finditer(r",+(\s+)", text)]
    pair = _pick_closest_to_mid(comma_pos, text, min_words=3)
    if pair is not None:
        return pair

    # 3. Sekundäre Konjunktionen / Übergänge
    sec_pos = [m.start(1) for m in SECONDARY_PIVOT_RE.finditer(text)]
    pair = _pick_closest_to_mid(sec_pos, text, min_words=2)
    if pair is not None:
        return pair

    # 4. Fallback: Wortmitte
    half = len(words) // 2
    return " ".join(words[:half]), " ".join(words[half:])


def split_into_four_windows(text: str) -> list[str]:
    """Erzeugt 4 überlappende Wortfenster über den Satz, um lokale Stimmungs-Spitzen zu finden."""
    words = text.strip().split()
    n = len(words)
    if n <= 4:
        p1, p2 = split_into_two_parts(text)
        return [p1, p2, text, text]
    win_len = max(3, int(round(n * 0.42)))
    starts = np.linspace(0, max(0, n - win_len), 4).round().astype(int)
    return [" ".join(words[s : s + win_len]) for s in starts]


def lower_first(s: str) -> str:
    s = s.strip()
    if len(s) > 1 and not s.startswith(("I ", "I'", "I’")):
        return s[0].lower() + s[1:]
    return s


def build_corpus_contrast(text_df: pd.DataFrame, corpus_name: str, rng: np.random.Generator) -> pd.DataFrame:
    sub_corpus = text_df[text_df["corpus"] == corpus_name]
    pos_openers = [
        "Oh great", "Oh wonderful", "Fantastic news", "How lovely", "Just brilliant",
        "What a treat", "Lucky me", "Oh joy", "What a perfect day", "I am so thrilled",
        "It makes me so happy", "Nothing beats this", "Best day ever", "Oh awesome",
        "Thank goodness", "How delightful", "What a pleasant surprise", "Simply amazing",
    ]
    neg_openers = [
        "How terrible", "What a nightmare", "It is so frustrating", "I am really upset",
        "Such bad news", "What a disaster", "I hate this so much", "It makes me angry",
        "Worst day ever", "So annoying", "It is awful", "I am really sad",
        "What a horrible day", "Unfortunately", "It breaks my heart", "I am furious",
    ]
    pos_frames = [
        "I just love how", "I am so excited that", "It is always a pleasure when",
        "Nothing makes me happier than when", "I am so glad that", "What a wonderful feeling when",
        "I really enjoy it when", "It is just fantastic that", "It warms my heart that",
        "I cannot wait for when", "What a blessing that", "I am thrilled to hear that",
    ]
    neg_frames = [
        "I really hate how", "I am so annoyed that", "It is always frustrating when",
        "Nothing makes me angrier than when", "I am so sad that", "What a terrible feeling when",
        "I really dislike it when", "It is just awful that", "It bothers me so much that",
        "I dread the moment when", "What a tragedy that", "I am upset to hear that",
    ]
    mid_connectors = [", ", " - ", ", and ", ", because ", ", especially when ", " while ", " after ", ", yet "]

    rows = []
    for split in ("train", "val", "test"):
        sp = sub_corpus[sub_corpus["split"] == split]
        joy_sents = [clean_spoken_text(t) for t in sp[sp["emotion"] == "joy"]["text"] if 4 <= len(str(t).split()) <= 18]
        neg_sents = [clean_spoken_text(t) for t in sp[sp["emotion"].isin(["anger", "sadness"])]["text"] if 4 <= len(str(t).split()) <= 18]
        neu_sents = [clean_spoken_text(t) for t in sp[sp["emotion"] == "neutral"]["text"] if 4 <= len(str(t).split()) <= 18]
        if len(joy_sents) < 20 or len(neg_sents) < 20:
            continue

        n_samples = 2200 if split == "train" else 450
        for i in range(n_samples):
            mode = i % 6
            if mode == 0:
                # KONTRARIETÄT 1: Echter Joy-Satz + echter Anger/Sadness-Satz (pos -> neg)
                s1 = rng.choice(joy_sents).rstrip(".!?")
                s2 = lower_first(rng.choice(neg_sents))
                full = f"{s1}{rng.choice(mid_connectors)}{s2}"
                label = 1
            elif mode == 1:
                # KONTRARIETÄT 2: Echter Anger/Sadness-Satz + echter Joy-Satz / positiver Ausruf (neg -> pos)
                s1 = rng.choice(neg_sents).rstrip(".!?")
                s2 = lower_first(rng.choice(joy_sents)) if rng.random() < 0.7 else lower_first(rng.choice(pos_openers))
                full = f"{s1}{rng.choice(mid_connectors)}{s2}"
                label = 1
            elif mode == 2:
                # KONTRARIETÄT 3: Positiver Rahmen / Ausruf + negatives Ereignis (oder negativer Rahmen + Joy)
                if rng.random() < 0.75:
                    s1 = rng.choice(pos_frames if rng.random() < 0.65 else pos_openers)
                    s2 = lower_first(rng.choice(neg_sents))
                    sep = " " if s1 in pos_frames else rng.choice([", ", " - ", "! ", " "])
                else:
                    s1 = rng.choice(neg_frames if rng.random() < 0.65 else neg_openers)
                    s2 = lower_first(rng.choice(joy_sents))
                    sep = " " if s1 in neg_frames else rng.choice([", ", " - ", "! ", " "])
                full = f"{s1}{sep}{s2}"
                label = 1
            elif mode == 3:
                # KONSISTENT 1 (Gegenprobe zu mode 2!): Positiver Rahmen + Joy ODER Negativer Rahmen + Neg
                if rng.random() < 0.5:
                    s1 = rng.choice(pos_frames if rng.random() < 0.65 else pos_openers)
                    s2 = lower_first(rng.choice(joy_sents))
                    sep = " " if s1 in pos_frames else rng.choice([", ", " - ", "! ", " "])
                else:
                    s1 = rng.choice(neg_frames if rng.random() < 0.65 else neg_openers)
                    s2 = lower_first(rng.choice(neg_sents))
                    sep = " " if s1 in neg_frames else rng.choice([", ", " - ", "! ", " "])
                full = f"{s1}{sep}{s2}"
                label = 0
            elif mode == 4:
                # KONSISTENT 2 (Gegenprobe zu mode 0/1!): Zwei gleichgerichtete echte Sätze (pos+pos, neg+neg, neu+neu)
                pool = joy_sents if (i % 3 == 0) else (neg_sents if (i % 3 == 1) else (neu_sents or joy_sents))
                s1 = rng.choice(pool).rstrip(".!?")
                s2 = lower_first(rng.choice(pool))
                full = f"{s1}{rng.choice(mid_connectors)}{s2}"
                label = 0
            else:
                # KONSISTENT 3: Einzelner natürlicher Originalsatz aus dem Korpus ohne inneren Bruch
                pool = joy_sents if (i % 3 == 0) else (neg_sents if (i % 3 == 1) else (neu_sents or joy_sents))
                full = rng.choice(pool)
                label = 0

            p1, p2 = split_into_two_parts(full)
            rows.append({"text": full, "part_1": p1, "part_2": p2, "label": label, "corpus": corpus_name, "split": split})

    return pd.DataFrame(rows)


def main() -> None:
    rng = np.random.default_rng(42)
    text_df = pd.read_csv(DATA_DIR / "text_combined.csv")
    dfs = [build_corpus_contrast(text_df, c, rng) for c in ("carer", "dailydialog", "emocontext", "goemotions")]
    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.drop_duplicates(subset=["text"]).reset_index(drop=True)
    combined["emotion"] = np.where(combined["label"] == 1, "contrast", "consistent")

    out_path = DATA_DIR / "text_contrast.csv"
    combined.to_csv(out_path, index=False)
    print(f"Gespeichert: {out_path} ({len(combined)} Sätze)")
    print(combined.groupby(["corpus", "split", "emotion"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
