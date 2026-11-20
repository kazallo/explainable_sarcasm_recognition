"""Experte 2: Übertreibungs-Detektor (Hyperbole & Intensifier Detector).

Extrem leichtgewichtig (< 0.2 ms Rechenzeit, kein zusätzliches neuronales Netz nötig!):
Sucht nach typischen sprachlichen Übertreibungen, die im Englischen fast immer
als Verstärker für Sarkasmus genutzt werden ("literally the best day of my life",
"absolute masterpiece", "pure genius", "could not be happier").

Merkmale:
  1. Absolute Verstärker (literally, absolutely, totally, completely, utterly, insanely)
  2. Superlative & Extrem-Attribute (best ever, greatest, worst, purest, perfection, masterpiece)
  3. Extrem-Metaphern (nightmare, disaster, miracle, godsend, dying of joy/laughter)
  4. Orthographische Betonung (GROSSSCHREIBUNG einzelner Wörter wie "SO good", "BEST", Satzzeichen wie "!!")
"""

import re

ABSOLUTE_INTENSIFIERS = {
    "literally", "absolutely", "absolute", "totally", "total", "completely", "complete",
    "utterly", "utter", "insanely", "purely", "pure", "entirely", "entire", "truly",
    "infinitely", "definitely", "unbelievably", "undeniably", "100%", "forever",
}

EXTREME_SUPERLATIVES = {
    "best", "greatest", "worst", "purest", "smartest", "dumbest", "easiest", "hardest",
    "happiest", "saddest", "brightest", "darkest", "finest", "luckiest", "cleanest",
}

EXTREME_NOUNS_ADJS = {
    "masterpiece", "genius", "miracle", "paradise", "perfection", "godsend", "savior",
    "nightmare", "disaster", "catastrophe", "hell", "tragedy", "abomination", "blessing",
    "lifetime", "world-class", "legendary", "flawless", "spectacular", "horrendous",
}

EXTREME_PHRASES = [
    r"\bbest\s+(day|thing|moment|ever|of\s+my\s+life)\b",
    r"\bworst\s+(day|thing|moment|ever|of\s+my\s+life)\b",
    r"\bcould(n't| not)\s+be\s+(better|happier|worse)\b",
    r"\bdying\s+(of|from|to)\b",
    r"\bpure\s+genius\b",
    r"\ball\s+time\s+favorite\b",
    r"\bmade\s+my\s+(day|entire\s+life)\b",
    r"\bworld\s+record\b",
    r"\bthank\s+(god|goodness|the\s+heavens)\b",
]


def analyze_hyperbole(text: str) -> dict:
    """Erkennt sprachliche Übertreibungen, Superlative und Extrem-Verstärker."""
    raw_text = text.strip()
    words = re.findall(r"\b[A-Za-z']+\b", raw_text)
    lower_words = [w.lower() for w in words]
    lower_text = raw_text.lower()

    detected_markers = []
    score_points = 0.0

    # 1. Absolute Intensivierer
    for w in lower_words:
        if w in ABSOLUTE_INTENSIFIERS:
            detected_markers.append(w)
            score_points += 0.35

    # 2. Superlative & Extrem-Wörter
    for w in lower_words:
        if w in EXTREME_SUPERLATIVES or (w.endswith("est") and len(w) >= 6):
            detected_markers.append(w)
            score_points += 0.30
        elif w in EXTREME_NOUNS_ADJS:
            detected_markers.append(w)
            score_points += 0.40

    # 3. Typische Übertreibungs-Phrasen
    for pattern in EXTREME_PHRASES:
        m = re.search(pattern, lower_text)
        if m:
            detected_markers.append(m.group(0))
            score_points += 0.45

    # 4. Form-Marker (Großschreibung von Fokus-Wörtern, z. B. "I am SO happy", "BEST ever")
    caps_emphasis = [w for w in words if w.isupper() and len(w) >= 2 and w not in {"I", "A", "OK", "TV", "USA", "AI"}]
    if caps_emphasis:
        detected_markers.extend(caps_emphasis)
        score_points += 0.25 * min(len(caps_emphasis), 2)

    if "!!" in raw_text or "!?" in raw_text or "?!" in raw_text:
        detected_markers.append("!!")
        score_points += 0.20

    # Score auf 0..1 normieren
    hyperbole_score = float(np_clip := min(1.0, score_points))
    unique_markers = list(dict.fromkeys(detected_markers))

    if hyperbole_score >= 0.65:
        level = "extreme"
        summary = f"Starke Übertreibung ({len(unique_markers)} Signalwörter: {', '.join(unique_markers[:3])})."
    elif hyperbole_score >= 0.30:
        level = "moderate"
        summary = f"Leichte Übertreibung ({', '.join(unique_markers[:2])})."
    else:
        level = "none"
        summary = "Keine auffällige Übertreibung."

    return {
        "hyperbole_score": round(hyperbole_score, 3),
        "level": level,
        "is_hyperbolic": hyperbole_score >= 0.30,
        "markers": unique_markers,
        "summary": summary,
    }
