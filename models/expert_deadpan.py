"""Experte 1: Stimm-Stil-Detektor (Deadpan / Monoton vs. Theatralisch / Überdehnt vs. Natürlich).

Dieser Experte ist extrem leichtgewichtig: Er braucht KEIN neues neuronales Netz,
sondern wertet blitzschnell (< 0.1 ms) die 20 bereits berechneten Praat-Prosodie-Merkmale aus:
  - f0_std, f0_range, f0_iqr: Tonhöhen-Schwankung & Auslenkung
  - rms_std, rms_range, rms_max_ratio: Lautstärke-Dynamik
  - speaking_rate, duration: Sprechtempo und Silbendehnung

Ausgabe:
  - style: "deadpan" | "theatrical" | "natural"
  - deadpan_score: 0.0 .. 1.0 (wie monoton/trocken klingt die Stimme?)
  - theatrical_score: 0.0 .. 1.0 (wie künstlich überdehnt/singsangartig?)
  - natural_score: 0.0 .. 1.0
  - summary: Deutsche Erklärung für die Live-Demo
"""

import numpy as np

# Typische statistische Schwellenwerte für englische Sprache bei 16 kHz (Halbtöne F0)
DEADPAN_PITCH_STD_MAX = 1.6      # Geringe Tonhöhen-Schwankung (Halbtöne)
DEADPAN_PITCH_IQR_MAX = 2.2
DEADPAN_RMS_STD_MAX = 5.5        # Kaum Lautstärke-Dynamik

THEATRICAL_PITCH_RANGE_MIN = 8.5 # Hohe Tonhöhen-Spannweite (Halbtöne)
THEATRICAL_PITCH_IQR_MIN = 3.8
THEATRICAL_RATE_MAX = 2.5        # Gedehntes, langsames Tempo bei sarkastischem Sing-Sang


def analyze_prosody_style(prosody_vec: np.ndarray) -> dict:
    """Klassifiziert den akustischen Vortragsstil aus dem 20-dim Prosodie-Vektor."""
    if prosody_vec.ndim == 2:
        prosody_vec = prosody_vec[0]
    p = np.asarray(prosody_vec, dtype="float32")
    if len(p) < 20 or p[13] < 0.2:  # Dauer < 0.2 s
        return {
            "style": "natural",
            "deadpan_score": 0.0,
            "theatrical_score": 0.0,
            "natural_score": 1.0,
            "summary": "Audio zu kurz für Stil-Analyse.",
        }

    f0_std = float(p[1])
    f0_range = float(p[4])
    f0_iqr = float(p[5])
    f0_end_diff = float(p[7])
    rms_std = float(p[9])
    speaking_rate = float(p[15])

    # 1. Deadpan-Score (Monotonie in Pitch und Lautstärke)
    pitch_flatness = np.clip((DEADPAN_PITCH_STD_MAX - f0_std) / 1.1, 0.0, 1.0)
    iqr_flatness = np.clip((DEADPAN_PITCH_IQR_MAX - f0_iqr) / 1.3, 0.0, 1.0)
    rms_flatness = np.clip((DEADPAN_RMS_STD_MAX - rms_std) / 3.0, 0.0, 1.0)
    deadpan_raw = 0.50 * pitch_flatness + 0.30 * iqr_flatness + 0.20 * rms_flatness
    deadpan_score = float(np.clip(deadpan_raw, 0.0, 1.0))

    # 2. Theatrical-Score (Singsang / übertriebene Tonhöhensprünge)
    range_exaggeration = np.clip((f0_range - 6.5) / 5.5, 0.0, 1.0)
    iqr_exaggeration = np.clip((f0_iqr - 2.8) / 3.0, 0.0, 1.0)
    end_glide = np.clip(abs(f0_end_diff) / 3.5, 0.0, 1.0)
    elongation = np.clip((3.0 - speaking_rate) / 1.5, 0.0, 1.0) if speaking_rate > 0.5 else 0.0
    theatrical_raw = 0.40 * range_exaggeration + 0.30 * iqr_exaggeration + 0.15 * end_glide + 0.15 * elongation
    theatrical_score = float(np.clip(theatrical_raw, 0.0, 1.0))

    # 3. Normalisierter Stil
    scores = np.array([deadpan_score, theatrical_score, 0.40], dtype="float32")
    exp = np.exp(scores * 3.0)
    probs = exp / exp.sum()

    if deadpan_score >= 0.45 and deadpan_score > theatrical_score:
        style = "deadpan"
        summary = f"Deadpan (trocken/monoton): Kaum Tonhöhen-Schwankung (σ={f0_std:.1f} Halbtöne), flache Dynamik."
    elif theatrical_score >= 0.45 and theatrical_score > deadpan_score:
        style = "theatrical"
        summary = f"Theatralisch/Überdehnt: Hohe Tonhöhen-Spannweite ({f0_range:.1f} Halbtöne), gedehnte Vokale."
    else:
        style = "natural"
        summary = f"Natürliche Sprechmelodie: Normale Tonhöhen-Schwankung (σ={f0_std:.1f} Halbtöne, {speaking_rate:.1f} Silben/s)."

    return {
        "style": style,
        "deadpan_score": round(float(probs[0]), 3),
        "theatrical_score": round(float(probs[1]), 3),
        "natural_score": round(float(probs[2]), 3),
        "f0_std": round(f0_std, 2),
        "f0_range": round(f0_range, 2),
        "summary": summary,
    }
