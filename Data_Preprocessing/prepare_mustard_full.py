"""Extrahiert die 690 Audio-Spuren (16 kHz Mono WAV) aus data/mmsd_raw_data.zip
nach data/mustard_audio/<clip_id>.wav und räumt die 1.4-GB-Videos danach wieder auf.
"""

import json
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = DATA_DIR / "mustard_audio"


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
    zip_path = DATA_DIR / "mmsd_raw_data.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"{zip_path} nicht gefunden.")

    with open(DATA_DIR / "mustard_sarcasm.json") as f:
        meta = json.load(f)
    keys = set(meta.keys())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.namelist()
            # Suche ausschließlich die Ziel-Utterance-Videos (nicht context_final)
            for name in members:
                if not name.endswith(".mp4"):
                    continue
                if "context" in name.lower():
                    continue
                stem = Path(name).stem
                if stem in keys:
                    extracted = Path(zf.extract(name, tmp))
                    tasks.append((stem, extracted, OUT_DIR / f"{stem}.wav"))

        print(f"Konvertiere {len(tasks)} MUStARD-Clips nach 16-kHz-WAV …", flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(convert_one, tasks))

    wav_count = len(list(OUT_DIR.glob("*.wav")))
    print(f"Fertig! {wav_count} WAV-Dateien in {OUT_DIR}")
    if wav_count >= 650:
        zip_path.unlink()
        print(f"Temporäres Archiv gelöscht: {zip_path.name}")


if __name__ == "__main__":
    main()
