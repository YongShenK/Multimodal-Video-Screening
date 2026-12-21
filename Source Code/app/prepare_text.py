"""Fetch the pinned public speech model, hate classifier, OCR weights and benchmark files."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEXT_VERSION = "whisper-tiny-20s-ppocr6-4f-roberta-r4-v1"
SPEECH_REV = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
HATE_REV = "391c99ab8b3f65beb77746a2cf6ddf1ddf9817e6"
DATA_REV = "01d742279dac941981f53806154481c0e15ee686"
EXPECTED = {
    (
        "speech",
        "model.safetensors",
    ): "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395",
    (
        "hate",
        "model.safetensors",
    ): "96624a468e48566db8921a56d08126426da606f0c8c78cfb8ec9e407c7bd5ffa",
    "dataset.json": "63bb3340fee0ec469b09690d04cb68f7c187787dd8b83807f071892c084967fb",
    "post_id_divisions.json": "c2fb0d89862e7897b11ea3e9380753f15a793482b4b70ad0532dfb1212212835",
    "dynahate-comparison.csv": "6e0aa7e598ab5b648cb1f0b48626a3e5f2e39a5abbd9fee998efa5a0b6cab4ca",
}


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = EXPECTED.get((dest.parent.name, dest.name), EXPECTED.get(dest.name))

    def file_hash(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    digest = file_hash(dest) if dest.is_file() else None
    if digest is None or (expected and digest != expected):
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            part = Path(f.name)
        try:
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--connect-timeout",
                    "20",
                    "--speed-limit",
                    "1024",
                    "--speed-time",
                    "120",
                    "-o",
                    str(part),
                    url,
                ],
                check=True,
            )
            if part.stat().st_size < 2:
                raise ValueError(f"Empty asset: {dest.name}")
            digest = file_hash(part)
            if expected and digest != expected:
                raise ValueError(f"Unexpected hash from the pinned source for {dest.name}.")
            os.replace(part, dest)
        finally:
            part.unlink(missing_ok=True)
    return {"file": dest.name, "source": url, "sha256": digest, "bytes": dest.stat().st_size}


def prepare(assets, data):
    items = []
    for folder, repo, rev, files in (
        (
            "speech",
            "openai/whisper-tiny",
            SPEECH_REV,
            "config.json generation_config.json model.safetensors preprocessor_config.json tokenizer.json tokenizer_config.json special_tokens_map.json normalizer.json",
        ),
        (
            "hate",
            "facebook/roberta-hate-speech-dynabench-r4-target",
            HATE_REV,
            "config.json merges.txt model.safetensors special_tokens_map.json tokenizer_config.json vocab.json",
        ),
    ):
        for name in files.split():
            items.append(
                (f"https://huggingface.co/{repo}/resolve/{rev}/{name}", assets / folder / name)
            )
    for name in ("dataset.json", "post_id_divisions.json", "README.md"):
        items.append(
            (
                f"https://raw.githubusercontent.com/hate-alert/HateXplain/{DATA_REV}/Data/{name}",
                data / name,
            )
        )
    items.append(
        (
            "https://raw.githubusercontent.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset/"
            "36f9dc849626bc2f6d2e1c2861db556294a2a947/Dynamically%20Generated%20Hate%20Dataset%20v0.2.3.csv",
            data / "dynahate-comparison.csv",
        )
    )
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        records = list(pool.map(lambda item: fetch(*item), items))
    receipt = assets / "sources.json"
    receipt.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Verified {len(records)} files ({sum(r['bytes'] for r in records):,} bytes).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ROOT / "weights/text")
    parser.add_argument("--data", type=Path, default=ROOT / "data/hatexplain")
    args = parser.parse_args()
    prepare(args.assets, args.data)
