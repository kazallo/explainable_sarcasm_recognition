# Explainable Sarcasm Recognition (`explainable_sarcasm_recognition`)

Erklärbare multimodale **Emotions- und Sarkasmuserkennung** für gesprochene englische Sprache – aus **Stimme (Akustik & Prosodie)** und **Wortlaut (Text)** in einer transparenten **3-Säulen-Late-Fusion-Architektur** mit Live-Web-Demo und SHAP-Erklärungen.

---

## Architektur: Transparente 3-Säulen-Late-Fusion

Statt eines undurchsichtigen Blackbox-Netzes über hochdimensionale Embeddings trennt das System die Erkennung in **drei spezialisierte Säulen** und führt sie über ein kompaktes, zu 100 % interpretierbares **Late-Fusion-MLP (33 Signale, 0 Blackbox-Embeddings)** zusammen:

```text
┌─────────────────────────────┐  ┌─────────────────────────────┐  ┌────────────────────────────────────┐
│ SÄULE 1: Text-Sarkasmus     │  │ SÄULE 2: Vokaler Indikator  │  │ SÄULE 3: Experten & Valenz-Bruch   │
│ roberta-base (2-Stufen)     │  │ Audio-Only MLP              │  │ • Stimm-Emotion (90,8 % UAR)       │
│ ~96,7k Pretrain + Spoken FT │  │ audEERING + Prosodie/Kontur │  │ • Wörtl. Text-Emotion (80,7 % UAR) │
│ → P_text_sarcasm            │  │ → P_vocal_sarcasm           │  │ • Valenz-Lücke (Stimme vs. Text)   │
│ + Auslösewörter (LOWO)      │  │                             │  │ • Deadpan / Theatralisch (Prosodie)│
└──────────────┬──────────────┘  └──────────────┬──────────────┘  │ • Innerer Satz-Kontrast          │
               │                                │                 │ • Hyperbel / Übertreibung          │
               │                                │                 │ • Weltwissen-LLM (Qwen2.5-1.5B)    │
               │                                │                 │ • Rhetorische Frage & Stimmverlauf │
               └───────────────┬────────────────┴─────────────────┴─────────────────┬──────────────────┘
                               ▼                                                    ▼
               ┌───────────────────────────────────────────────────────────────────────┐
               │           LATE-FUSION-MLP (checkpoints/sarcasm_3pillar.pt)            │
               │  33 interpretierbare Signale (Säule 1 + Säule 2 + 2 Interaktionen     │
               │  + 29 Experten-Signale) → Finaler Sarkasmus-Score + 12 SHAP-Gruppen   │
               └───────────────────────────────────────────────────────────────────────┘
```

### Erklärbarkeit auf zwei Ebenen
1. **SHAP-Beiträge (12 menschlich benannte Gruppen):** Zeigt für jede Äußerung exakt in Prozentpunkten, welche Säule bzw. welcher Experte Richtung *Sarkasmus* (`+`) oder *ehrliche Aussage* (`-`) gezogen hat.
2. **Detail-Experten & Erklärtext:** Jede darunterliegende Schicht liefert ihre eigenen Werte – inklusive **Leave-One-Word-Out Auslösewörtern** (Säule 1), Stimm- vs. Text-Valenz, Deadpan-Anteil, Satz-Split und einer deterministischen deutschen Zusammenfassung.

---

## Ergebnisse (Streng Episoden-Disjunkte Blind-Tests)

Alle Sarkasmus-Evaluationen erfolgen **ohne Video, ohne Gesprächskontext (0 % Context-Leakage)** und auf **komplett ungesehenen Episoden**:
- **PodSarc Blind-Test:** Komplette Podcast-Episoden `78–80` (`n = 1.026`, natürliche Verteilung: `39,4 %` Sarkasmus / `60,6 %` Nicht-Sarkasmus)
- **MUStARD++ Blind-Test:** `20 %` komplette TV-Episoden-/Szenen-Blöcke (`n = 260`, balanciert: `133` Sarkasmus / `127` Nicht-Sarkasmus)

### 1. Sarkasmus-Ablation (Einzelsäulen vs. 3-Säulen-Fusion)

| Modell | PodSarc Ep. 78–80 (`n = 1.026`) | MUStARD++ TV-Blöcke (`n = 260`) | Kombiniert (`n = 1.286`) |
| :--- | :---: | :---: | :---: |
| **Säule 3 allein** – 29 explizite Experten & Valenz-Bruch | 71,35 % Acc · 68,34 % F1 · 0,784 AUC | 55,77 % Acc · 55,76 % F1 · 0,616 AUC | – |
| **Säule 2 allein** – Vokaler Sarkasmus (`vocal_sarcasm.pt`) | 71,54 % Acc · 68,76 % F1 · 0,790 AUC | 69,23 % Acc · 69,21 % F1 · 0,762 AUC | – |
| **Säule 1 allein** – Text-Sarkasmus (`~97k`, `text_sarcasm_ft`) | 75,44 % Acc · 72,49 % F1 · 0,832 AUC | 66,15 % Acc · 66,15 % F1 · 0,721 AUC | – |
| **★ 3-Säulen-Late-Fusion-MLP** (`sarcasm_3pillar.pt`) | **78,07 % Acc** · **76,40 % F1** · **0,854 AUC** | **72,31 % Acc** · **72,25 % F1** · **0,781 AUC** | **76,91 % Acc** · **75,91 % F1** · **0,841 AUC** |
| **★ 3-Säulen-Ensemble** (MLP + HistGradientBoosting) | 77,68 % Acc · 75,70 % F1 · **0,856 AUC** | **73,46 % Acc** · **73,43 % F1** · 0,780 AUC | – |

### 2. Precision & Recall (`sarcasm_3pillar.pt`, Schwelle `0.50`)

| Datensatz | Sarkasmus (`P / R / F1`) | Nicht-Sarkasmus (`P / R / F1`) | Macro (`P / R / F1`) |
| :--- | :---: | :---: | :---: |
| **PodSarc** (`n = 1.026`) | 75,64 % / 65,35 % / 70,12 % | 79,32 % / 86,33 % / 82,68 % | 77,48 % / 75,84 % / 76,40 % |
| **MUStARD++** (`n = 260`) | 71,94 % / 75,19 % / 73,53 % | 72,73 % / 69,29 % / 70,97 % | 72,33 % / 72,24 % / 72,25 % |
| **Kombiniert** (`n = 1.286`) | 74,59 % / 67,78 % / 71,02 % | 78,32 % / 83,44 % / 80,80 % | 76,46 % / 75,61 % / 75,91 % |

### 3. Basis-Emotionsmodelle (4 Klassen: `anger`, `joy`, `neutral`, `sadness`)

| Modell | Merkmale / Architektur | Test-Metrik |
| :--- | :--- | :---: |
| **Stimm-Emotion** (`best_*_nomeld_spknorm.pt`) | `HuBERT` + `wav2vec2` + `audEERING` + Prosodie + Live-Sprecher-Normierung | **90,8 % UAR** |
| **Wörtliche Text-Emotion & Valenz** (`text_emotion_ft/`) | Fine-tuned `roberta-large` (105.964 Sätze, ohne MELD-Ironie) | **80,74 % UAR** · `0,301` Valenz-MAE |

---

## Live-Web-Demo starten

```bash
uv sync
uv run demos/audio_demo.py
```

Danach im Browser **`http://127.0.0.1:8000`** öffnen.

**Funktionen der Demo (`demos/audio_demo.py` & `demos/index.html`):**
- **4-Schritte-Sprecher-Kalibrierung:** Misst deine persönliche Stimmlage (Neutral, Joy, Anger, Sadness) live ein.
- **Mikrofon-Aufnahme & Audio-Upload:** Automatische englische Transkription über `openai/whisper-base.en` (oder manueller Satz).
- **Nur-Text-Modus:** Direktes Testen von wörtlicher Text-Emotion, Säule 1 (Text-Sarkasmus + Auslösewörter), Satz-Kontrast, Hyperbel, Weltwissen-LLM und Rhetorik.
- **Erklärbare Synthese:** Sarkasmus-Score, deutscher Erklärtext, Top-6-SHAP-Balken und Detail-Karten für alle Säulen & Experten.

---

## Trainings-Pipeline (Übersicht)

```bash
# 1. Stimm-Emotionsmodell (Audio-Features & Fusion-Netz)
uv run data_preprocessing/build_combined_csv.py
uv run features/extract_hubert.py combined
uv run features/extract_wav2vec.py combined
uv run features/extract_audeering.py combined
uv run features/extract_prosody.py combined
uv run models/train_best.py

# 2. Wörtliches Text-Emotionsmodell (roberta-large)
uv run models/train_text_emotion_ft.py

# 3. 3-Säulen-Sarkasmus-Pipeline (Episoden-getrennt)
uv run models/train_vocal_sarcasm.py      # Säule 2: Audio-Only (checkpoints/vocal_sarcasm.pt)
uv run models/train_text_sarcasm.py       # Säule 1: ~97k 2-Stufen Text-Sarkasmus (checkpoints/text_sarcasm_ft/)
uv run models/train_3pillar_fusion.py     # Late-Fusion-MLP (checkpoints/sarcasm_3pillar.pt)
```

---

## Projektstruktur

- `data_preprocessing/` – Datensatz-Aufbereitung & sprecher-/episoden-getrennte Splits
- `features/` – Feature-Extraktion (`HuBERT`, `wav2vec2`, `audEERING`, Praat-Prosodie + zeitliche Prosodie-Kontur)
- `models/` – Trainings-Skripte für alle Basis-Modelle, Experten (inkl. lokalem `Qwen2.5-1.5B-Instruct` Weltwissen-Experten) und die 3-Säulen-Late-Fusion
- `demos/` – Flask-Backend (`audio_demo.py`) & Browser-Oberfläche (`index.html`)
- `results/` – Gespeicherte Ablations- und Evaluations-JSONs

> **Hinweis:** Große Datensätze (`data/`) und trainierte Modellgewichte (`checkpoints/`) sind bewusst per `.gitignore` vom Repository ausgeschlossen.

## Datensätze
- **Stimm-Emotion:** CREMA-D, RAVDESS, ESD, IEMOCAP, SAVEE, TESS
- **Wörtliche Text-Emotion:** GoEmotions, TweetEval, ISEAR, DAIR-AI Emotions
- **Text-Sarkasmus (Pretraining Säule 1):** SARC, FigLang2020, iSarcasmEval, TweetEval Irony
- **Multimodaler Sarkasmus (Audio + Text):** PodSarc (`11.024` Clips, 30 Episoden), MUStARD++ (`1.201` Clips)
