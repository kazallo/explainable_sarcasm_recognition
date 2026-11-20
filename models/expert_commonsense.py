"""Experte 3: Alltags-Plausibilitäts-Detektor (Common-Sense & Situational Incongruity).

Extrem leichtgewichtig (< 0.2 ms Rechenzeit, kein schweres Modell nötig):
Erkennt, ob im Satz ein objektiv unangenehmes Alltags-Ereignis vorkommt
(Stau, Regen, Warten, Wecker, Zahnarzt, Computerabsturz, Montag)
und ob dieses mit einer scheinbar positiven Haltung ("love", "favorite",
"can't wait", "so glad", "best", "pleasure") kombiniert wird.

Kombination aus unangenehmer Situation + positiver Wertung ist eines der
stärksten Common-Sense-Signale für Sarkasmus überhaupt:
  - "I just love standing in the freezing rain." -> Klares Alltags-Widerspruchs-Signal!
  - "I really hate standing in the freezing rain." -> Konsistente Beschwerde (kein Sarkasmus).
"""

import re

# Typische Situationen, die objektiv als lästig/negativ gelten
UNPLEASANT_SITUATIONS = {
    "traffic_travel": [
        r"\btraffic\b", r"\btraffic\s+jam\b", r"\bdelayed\b", r"\bdelay\b",
        r"\bflight\s+cancel", r"\bcancelled\s+flight\b", r"\btrain\s+cancel",
        r"\bmissed\s+(my|the)\s+(bus|train|flight)\b", r"\bstuck\s+in\s+traffic\b",
        r"\bred\s+lights?\b", r"\bcommute\b", r"\bflat\s+tire\b",
    ],
    "waiting_queuing": [
        r"\bwait(ing)?\s+in\s+(line|traffic)\b", r"\bwait(ing)?\s+(for\s+hours|forever)\b",
        r"\blong\s+queue\b", r"\bon\s+hold\b", r"\bhold\s+music\b", r"\bwaiting\s+room\b",
    ],
    "bad_weather": [
        r"\bfreezing\s+rain\b", r"\bsoak(ing|ed)?\s+wet\b", r"\bpouring\s+rain\b",
        r"\bfreezing\s+cold\b", r"\bheatwave\b", r"\bblizzard\b", r"\bhailstorm\b",
    ],
    "tech_failure": [
        r"\bcrashed?\b", r"\bblue\s+screen\b", r"\bdead\s+battery\b", r"\bbattery\s+died\b",
        r"\bwi-?fi\s+(is\s+)?down\b", r"\blost\s+(my\s+)?(data|files|work|code)\b",
        r"\bbroke(n)?\s+down\b", r"\berror\s+404\b", r"\bserver\s+down\b",
    ],
    "chores_routine": [
        r"\balarm\s+clock\b", r"\bwaking\s+up\s+at\s+[456]\b", r"\bmonday\s+morning\b",
        r"\bovertime\b", r"\bdoing\s+(my\s+)?taxes\b", r"\bdentist\b", r"\broot\s+canal\b",
        r"\bcleaning\s+the\s+toilet\b", r"\bunpaid\s+bills?\b",
    ],
    "physical_annoyance": [
        r"\bheadache\b", r"\bmigraine\b", r"\bstomach\s*ache\b", r"\bfood\s+poisoning\b",
        r"\bspilled\s+(my\s+)?(coffee|tea|drink)\b", r"\bstubbed\s+my\s+toe\b",
    ],
}

# Positive Haltungen / Prädikate
POSITIVE_ATTITUDES = [
    r"\b(just\s+)?love\b", r"\badore\b", r"\bfavorite\b", r"\ball-?time\s+favorite\b",
    r"\bcan('t| not)\s+wait\b", r"\bso\s+(glad|happy|thrilled|excited)\b",
    r"\bwhat\s+a\s+(treat|blessing|pleasure|joy)\b", r"\bbest\s+(part|thing|feeling)\b",
    r"\bnothing\s+(beats|better\s+than)\b", r"\benjoy(ing)?\b", r"\bluckiest\b",
    r"\bthank\s+(goodness|god)\b",
]

# Negative/Normale Haltungen (zur Unterscheidung von echter Beschwerde)
NEGATIVE_ATTITUDES = [
    r"\bhate\b", r"\bdespise\b", r"\bannoyed\b", r"\bterrible\b", r"\bawful\b",
    r"\bsick\s+of\b", r"\btired\s+of\b", r"\bfrustrated\b", r"\bunfortunate\b",
]


def analyze_commonsense(text: str) -> dict:
    """Prüft auf Widerspruch zwischen unangenehmer Alltagssituation und positiver Bewertung."""
    lower_text = text.lower().strip()

    detected_situations = []
    for cat_name, patterns in UNPLEASANT_SITUATIONS.items():
        for pat in patterns:
            m = re.search(pat, lower_text)
            if m:
                detected_situations.append((cat_name, m.group(0)))

    detected_positives = []
    for pat in POSITIVE_ATTITUDES:
        m = re.search(pat, lower_text)
        if m:
            detected_positives.append(m.group(0))

    detected_negatives = []
    for pat in NEGATIVE_ATTITUDES:
        m = re.search(pat, lower_text)
        if m:
            detected_negatives.append(m.group(0))

    has_unpleasant = len(detected_situations) > 0
    has_positive = len(detected_positives) > 0
    has_negative = len(detected_negatives) > 0

    # Common-Sense-Widerspruch: unangenehmes Thema + positive Haltung
    if has_unpleasant and has_positive:
        clash_score = 0.88 if not has_negative else 0.65
        sit_text = detected_situations[0][1]
        pos_text = detected_positives[0]
        cat = detected_situations[0][0]
        summary = (
            f"Alltags-Widerspruch ({cat}): Lästiges Ereignis ('{sit_text}') "
            f"wird mit positiver Haltung ('{pos_text}') beschrieben."
        )
        is_clash = True
    elif has_unpleasant and has_negative:
        clash_score = 0.05
        sit_text = detected_situations[0][1]
        summary = f"Konsistente Beschwerde: Lästiges Ereignis ('{sit_text}') wird negativ bewertet."
        is_clash = False
    else:
        clash_score = 0.0
        summary = "Kein auffälliger Alltags-Situations-Widerspruch."
        is_clash = False

    return {
        "clash_score": round(clash_score, 3),
        "is_clash": is_clash,
        "situations": [s[1] for s in detected_situations],
        "positive_attitudes": detected_positives,
        "summary": summary,
    }
