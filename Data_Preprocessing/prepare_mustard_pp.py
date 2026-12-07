"""Bereitet MUStARD++ (1.202 Clips) für das Sarkasmus-Meta-Training vor:
1. Erzeugt data/mustard_pp_sarcasm.json aus data/mustard_pp_text.csv.
2. Konvertiert alle final_utterance_videos/*.mp4 aus ~/Downloads/all_videos-*.zip
   nach data/mustard_pp_audio/<KEY>.wav (16 kHz Mono WAV).
"""

import json
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = DATA_DIR / "mustard_pp_audio"


def build_json() -> dict:
    df = pd.read_csv(DATA_DIR / "mustard_pp_text.csv")
    scenes: dict[str, list[str]] = {}
    for _, row in df[df["Sarcasm"].isna()].iterrows():
        sc = str(row["SCENE"]).strip()
        sent = str(row["SENTENCE"]).strip()
        if sent and sent.lower() != "nan":
            scenes.setdefault(sc, []).append(sent)

    meta: dict[str, dict] = {}
    for _, row in df[df["Sarcasm"].notna()].iterrows():
        key = str(row["KEY"]).strip()
        sc = str(row["SCENE"]).strip()
        meta[key] = {
            "utterance": str(row["SENTENCE"]).strip(),
            "context": scenes.get(sc, []),
            "sarcasm": bool(int(float(row["Sarcasm"]))),
            "sarcasm_type": str(row["Sarcasm_Type"]).strip() if pd.notna(row["Sarcasm_Type"]) else "",
            "show": str(row["SHOW"]).strip() if pd.notna(row["SHOW"]) else "",
            "speaker": str(row["SPEAKER"]).strip() if pd.notna(row["SPEAKER"]) else "",
        }
    out_json = DATA_DIR / "mustard_pp_sarcasm.json"
    with open(out_json, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Gespeichert: {out_json} ({len(meta)} Einträge)", flush=True)
    return meta


def convert_one(args: tuple[str, Path, Path]) -> str:
    key, mp4_path, wav_path = args
    if wav_path.exists():
        return key
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(mp4_path),
        "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path),
    ]
    subprocess.run(cmd, check=True)
    return key


def main() -> None:
    meta = build_json()
    keys = set(meta.keys())

    zips = sorted(Path.home().joinpath("Downloads").glob("all_videos-*.zip"))
    if not zips:
        raise FileNotFoundError("Keine all_videos-*.zip in ~/Downloads gefunden.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for zpath in zips:
            with zipfile.ZipFile(zpath, "r") as zf:
                for name in zf.namelist():
                    if not name.lower().endswith(".mp4"):
                        continue
                    if "final_utterance_videos" not in name:
                        continue
                    stem = Path(name).stem
                    if stem in keys and not (OUT_DIR / f"{stem}.wav").exists():
                        extracted = Path(zf.extract(name, tmp))
                        tasks.append((stem, extracted, OUT_DIR / f"{stem}.wav"))

        print(f"Konvertiere {len(tasks)} MUStARD++-Clips nach 16-kHz-WAV …", flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(convert_one, tasks))

    wavs = len(list(OUT_DIR.glob("*.wav")))
    print(f"Fertig! {wavs} WAV-Dateien in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
