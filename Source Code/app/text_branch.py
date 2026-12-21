"""Offline English hate screening of transcribed speech and sampled caption text."""

import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
import torch
from prepare_text import TEXT_VERSION
from video_orientation import display_pixels

ROOT = Path(__file__).resolve().parent
DEFAULT_ASSETS = ROOT / "weights/text"
THRESHOLD = 0.5
SOURCES = ("speech", "ocr")


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def _hate(assets):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    folder = Path(assets) / "hate"
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = (
        AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True)
        .to(_device())
        .eval()
    )
    indexes = [i for i, label in model.config.id2label.items() if label.lower() == "hate"]
    if len(indexes) != 1:
        raise ValueError("Expected one explicit hate output label.")
    return tokenizer, model, indexes[0]


@torch.inference_mode()
def score_texts(texts, assets, return_vectors=False):
    """Return hate scores and optionally the frozen RoBERTa first-token vectors."""
    tokenizer, model, index = _hate(str(assets))
    scores, vectors = [], []
    for i in range(0, len(texts), 32):
        inputs = tokenizer(
            texts[i : i + 32], padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to(model.device)
        hidden = model.roberta(**inputs).last_hidden_state
        probabilities = model.classifier(hidden).float().softmax(-1)[:, index]
        scores.extend(probabilities.cpu().tolist())
        if return_vectors:
            vectors.extend(hidden[:, 0].cpu().float().numpy())
    return scores, vectors


@lru_cache(maxsize=1)
def _whisper(assets):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    folder = Path(assets) / "speech"
    processor = WhisperProcessor.from_pretrained(folder, local_files_only=True)
    model = (
        WhisperForConditionalGeneration.from_pretrained(folder, local_files_only=True)
        .to(_device())
        .eval()
    )
    return processor, model


def _read_audio(path):
    """Place resampled samples on the visual timeline; retain gaps as digital silence."""
    with av.open(str(path), options={"protocol_whitelist": "file,pipe"}) as media:
        if not media.streams.audio:
            return None
        stream = media.streams.audio[0]
        video = media.streams.video[0] if media.streams.video else stream
        origin = float((video.start_time or 0) * video.time_base)
        chunks = []
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        current = 0
        for frame in media.decode(stream):
            for out in resampler.resample(frame):
                start = round((out.time - origin) * 16000) if out.time is not None else current
                arr = out.to_ndarray().reshape(-1)
                if start < 0:
                    arr, start = arr[-start:], 0
                if len(arr):
                    chunks.append((start, arr.copy()))
                    current = start + len(arr)
        for out in resampler.resample(None):
            arr = out.to_ndarray().reshape(-1)
            chunks.append((current, arr.copy()))
            current += len(arr)
    if not chunks:
        return np.empty(0, np.float32)
    audio = np.zeros(max(start + len(chunk) for start, chunk in chunks), dtype=np.float32)
    for start, chunk in chunks:
        audio[start : start + len(chunk)] = chunk
    return audio


@torch.inference_mode()
def _speech_records(path, assets):
    audio = _read_audio(path)
    if audio is None:
        return [], "no_audio", {}
    processor, model = _whisper(str(assets))
    records, foreign = [], 0
    languages = Counter()
    codes = {v: k[2:-2] for k, v in model.generation_config.lang_to_id.items()}
    for start in range(0, len(audio), 20 * 16000):
        chunk = audio[start : start + 20 * 16000]
        if len(chunk) < 1600 or float(np.sqrt(np.mean(chunk * chunk))) < 0.002:
            continue
        feat = processor.feature_extractor(
            chunk, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
        )
        features = feat.input_features.to(model.device)
        language = model.detect_language(features).item()
        languages[codes[language]] += 1
        if language != model.generation_config.lang_to_id["<|en|>"]:
            foreign += 1
            continue
        ids = model.generate(
            features,
            attention_mask=feat.attention_mask.to(model.device),
            language="en",
            task="transcribe",
            return_timestamps=True,
            max_new_tokens=180,
        )
        decoded = processor.tokenizer.decode(
            ids[0].cpu(), skip_special_tokens=True, output_offsets=True
        )
        duration = len(chunk) / 16000
        offsets = decoded.get("offsets") or [
            {"text": decoded.get("text", ""), "timestamp": (0.0, duration)}
        ]
        for group in offsets:
            a, b = group["timestamp"]
            lo, hi = max(0.0, a or 0.0), min(duration, b if b is not None else duration)
            if hi > lo and group["text"].strip():
                records.append((start / 16000 + lo, start / 16000 + hi, group["text"].strip()))
    status = (
        ("partial_english" if foreign else "ok")
        if records
        else ("non_english" if foreign else "no_signal")
    )
    return records, status, dict(languages)


@lru_cache(maxsize=1)
def _ocr():
    import rapidocr
    from rapidocr import RapidOCR

    packaged = Path(rapidocr.__file__).parent / "models"
    params = {
        "Global.log_level": "error",
        "Det.limit_type": "max",
        "Det.limit_side_len": 640,
        "EngineConfig.onnxruntime.intra_op_num_threads": 2,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    }
    for name, file in (
        ("Det", "PP-OCRv6_det_small.onnx"),
        ("Rec", "PP-OCRv6_rec_small.onnx"),
        ("Cls", "ch_ppocr_mobile_v2.0_cls_mobile.onnx"),
    ):
        checkpoint = packaged / file
        if not checkpoint.is_file():
            raise FileNotFoundError(f"RapidOCR wheel is missing {file}.")
        params[f"{name}.model_path"] = str(checkpoint)
    return RapidOCR(params=params)


def _ocr_frames(path):
    """Take four uniformly spaced frames at original caption resolution up to 768px."""
    with av.open(str(path), options={"protocol_whitelist": "file,pipe"}) as media:
        if not media.streams.video:
            return
        stream = media.streams.video[0]
        if stream.duration and stream.start_time is not None and stream.time_base:
            duration = float(stream.duration * stream.time_base)
            for t in np.linspace(0, duration, 4, endpoint=False):
                media.seek(
                    stream.start_time + int(t / float(stream.time_base)),
                    stream=stream,
                    backward=True,
                )
                for frame in media.decode(stream):
                    if frame.pts is None:
                        continue
                    stamp = float((frame.pts - stream.start_time) * stream.time_base)
                    if stamp + 1e-5 < t:
                        continue
                    ratio = min(1.0, 768 / max(frame.height, frame.width))
                    image = frame.reformat(
                        width=max(1, round(frame.width * ratio)),
                        height=max(1, round(frame.height * ratio)),
                        format="bgr24",
                    ).to_ndarray()
                    if stamp < duration:
                        yield max(0.0, stamp), min(duration, stamp + 0.5), display_pixels(frame, image)
                    break
            return
    from model import sample_frames

    frames, stamps, duration, _ = sample_frames(path, 1.0, 4)
    for stamp, frame in zip(stamps, frames):
        yield float(stamp), min(duration, stamp + 0.5), np.ascontiguousarray(
            np.asarray(frame)[:, :, ::-1]
        )


def _ocr_records(path):
    from py3langid.langid import classify

    records, foreign = [], 0
    languages = Counter()
    for start, end, frame in _ocr_frames(path):
        out = _ocr()(frame, use_cls=False)
        lines = [s for s, confidence in zip(out.txts or (), out.scores or ()) if confidence >= 0.65]
        text = re.sub(r"(?i)https?://\S+|@\w+", " ", " ".join(lines)).strip()
        if len(re.findall(r"[^\W\d_]+", text, re.UNICODE)) < 2:
            continue
        language = classify(text)[0]
        languages[language] += 1
        if language != "en":
            foreign += 1
            continue
        records.append((start, end, text))
    status = (
        ("partial_english" if foreign else "ok")
        if records
        else ("non_english" if foreign else "no_signal")
    )
    return records, status, dict(languages)


def requested_sources(modalities):
    if isinstance(modalities, str):
        modes = {"frames": (), "speech": ("speech",), "ocr": ("ocr",), "all": SOURCES}
        return modes[modalities]
    names = set(modalities)
    if not names <= {"frames", *SOURCES}:
        raise ValueError("Unexpected analysis modality.")
    return tuple(s for s in SOURCES if s in names)


def analyze_text(video_path, modalities="all", assets_dir=DEFAULT_ASSETS, include_text=False):
    """Produce timing, hate evidence, and internal 768-D vectors; transcripts stay in memory."""
    requested = requested_sources(modalities)
    coverage = dict.fromkeys(SOURCES, "not_requested")
    vectors = {s: [0.0] * 768 for s in SOURCES}
    observations, errors, languages, recognized = [], {}, {}, {}
    for source in requested:
        try:
            records, status, languages[source] = (
                _speech_records(video_path, assets_dir)
                if source == "speech"
                else _ocr_records(video_path)
            )
            if include_text:
                recognized[source] = [
                    {"start_seconds": a, "end_seconds": b, "text": t} for a, b, t in records
                ]
            if records:
                unique = list(dict.fromkeys(r[2] for r in records))
                scores, embeds = score_texts(unique, assets_dir, return_vectors=True)
                lookup = dict(zip(unique, scores))
                vectors[source] = np.mean(embeds, axis=0).tolist()
                observations.extend(
                    {
                        "start_seconds": float(a),
                        "end_seconds": float(b),
                        "label": "hate",
                        "score": lookup[t],
                        "source": source,
                    }
                    for a, b, t in records
                )
            coverage[source] = status
        except (OSError, ImportError, ValueError, RuntimeError, AttributeError) as err:
            coverage[source] = "error"
            errors[source] = type(err).__name__
    result = {
        "observations": observations,
        "events": [r for r in observations if r["score"] >= THRESHOLD],
        "coverage": coverage,
        "embeddings": vectors,
        "errors": errors,
        "languages": languages,
    }
    if include_text:
        result["recognized_text"] = recognized
    return result


def score_features(result, source):
    scores = np.array([o["score"] for o in result["observations"] if o["source"] == source])
    return (
        [float(scores.max()), float(scores.mean()), float(np.mean(scores >= THRESHOLD)), 1.0]
        if scores.size
        else [0.0] * 4
    )
