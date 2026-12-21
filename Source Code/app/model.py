"""Local visual moderation with weak supervision from whole-video labels."""
import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
from PIL import Image
from video_orientation import display_pixels


LABELS = ("safe", "adult", "harmful", "suicide")
FEATURE_VERSION = 1
PROJECT = Path(__file__).resolve().parent


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _small_rgb(frame):
    ratio = min(1., 320 / max(frame.width, frame.height))
    pixels = frame.reformat(width=max(1, round(frame.width * ratio)),
                            height=max(1, round(frame.height * ratio)), format="rgb24").to_image()
    return display_pixels(frame, pixels)


def _seek_samples(media, stream, interval, max_frames):
    # Indexed MP4s: decode from the preceding keyframe instead of all frames between samples.
    if not stream.duration or stream.start_time is None or not stream.time_base:
        return None
    duration = float(stream.duration * stream.time_base)
    step = max(interval, duration / max_frames)
    fps = float(stream.average_rate or 25)
    if duration < 12 or step < 1.5 or "mp4" not in media.format.name:
        return None
    frames, stamps = [], []
    try:
        for i in range(min(max_frames, math.ceil(duration / step))):
            target = i * step
            media.seek(stream.start_time + int(target / stream.time_base), stream=stream, backward=True)
            for frame in media.decode(stream):
                if frame.pts is None:
                    return None
                stamp = float((frame.pts - stream.start_time) * stream.time_base)
                if stamp + 1e-6 < target:
                    continue
                if (stamps and stamp <= stamps[-1]) or stamp - target > max(1., 2 / fps) or stamp >= duration:
                    return None
                frames.append(_small_rgb(frame))
                stamps.append(max(0., stamp))
                break
            else:
                return None
    except (OSError, av.FFmpegError):
        return None
    return frames, np.asarray(stamps), duration, step


def sample_frames(path, interval, max_frames):
    """Decode visual samples, normalizing PTS to the start of the clip."""
    if not math.isfinite(interval) or interval <= 0 or max_frames < 2:
        raise ValueError("Use a positive interval and at least two samples.")
    if not Path(path).is_file():
        raise ValueError(f"Video file does not exist: {path}")
    frames, timestamps = [], []
    try:
        options = {"protocol_whitelist": "file,pipe"}
        with av.open(str(path), options=options) as media:
            if not media.streams.video:
                raise ValueError("This file contains no video stream.")
            stream = media.streams.video[0]
            stream.codec_context.thread_count = 1
            result = _seek_samples(media, stream, interval, max_frames)
            if result is not None:
                return result
        with av.open(str(path), options=options) as media:
            if not media.streams.video:
                raise ValueError("This file contains no video stream.")
            stream = media.streams.video[0]
            stream.codec_context.thread_count = 2
            stream.thread_type = "AUTO"
            fps = float(stream.average_rate or 25)
            duration_hint = float((stream.duration or 0) * (stream.time_base or 0))
            step = max(interval, duration_hint / max_frames)
            first_pts = None
            next_at = 0.0
            last_end = 0.0
            for index, frame in enumerate(media.decode(stream)):
                pts = frame.time
                if first_pts is None and pts is not None:
                    first_pts = pts - index / fps
                stamp = max(0., pts - first_pts if pts is not None else index / fps)
                frame_length = float((getattr(frame, "duration", None) or 0) * (frame.time_base or 0))
                last_end = max(last_end, stamp + (frame_length or 1 / fps))
                if stamp + 1e-6 < next_at:
                    continue
                # With missing or understated metadata, thin evenly across the full clip.
                if len(frames) >= max_frames:
                    frames, timestamps = frames[::2], timestamps[::2]
                    step *= 2
                    next_at = timestamps[-1] + step
                    if stamp + 1e-6 < next_at:
                        continue
                frames.append(_small_rgb(frame))
                timestamps.append(stamp)
                next_at += (math.floor(max(0., stamp - next_at) / step) + 1) * step
    except (av.FFmpegError, OSError) as exc:
        raise ValueError(f"Cannot decode video ({type(exc).__name__}).") from exc
    if not frames:
        raise ValueError("No readable frames.")
    return frames, np.array(timestamps), last_end, step


def appearance_features(frame):
    """Fixed colour, spatial layout and edge descriptors for the CPU baseline."""
    rgb = np.asarray(frame.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    grid = rgb.reshape(4, 16, 4, 16, 3).mean(axis=(1, 3))
    histograms = [np.histogram(rgb[:, :, i], bins=12, range=(0, 1))[0] / 4096 for i in range(3)]
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    dy, dx = np.gradient(gray)
    edges = np.hypot(dx, dy).reshape(4, 16, 4, 16).mean(axis=(1, 3))
    return np.concatenate([grid.ravel(), *histograms, edges.ravel()]).astype(np.float32)


class FrameEncoder:
    def __init__(self, kind="baseline", weights=None, device="cpu"):
        self.kind, self.device = kind, device
        if kind == "clip":
            import timm
            import torch
            from timm.models.vision_transformer import checkpoint_filter_fn
            from torchvision import transforms
            self.device = torch.device("cuda:0" if str(device) == "0" else device)
            self.network = timm.create_model("vit_base_patch32_clip_quickgelu_224", pretrained=False, num_classes=512)
            state = torch.load(weights, map_location="cpu", weights_only=True)
            self.network.load_state_dict(checkpoint_filter_fn(state, self.network))
            self.network.eval().to(self.device)
            self.transform = transforms.Compose([
                transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
            ])
            self.mean = torch.tensor((.48145466,.4578275,.40821073),device=self.device)[None,:,None,None]
            self.std = torch.tensor((.26862954,.26130258,.27577711),device=self.device)[None,:,None,None]
        elif kind == "yolo":
            if weights is None or not Path(weights).is_file():
                raise ValueError("The YOLO encoder requires a local pretrained .pt file.")
            os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT / ".cache" / "yolo"))
            os.environ.setdefault("YOLO_OFFLINE", "true")
            os.environ.setdefault("YOLO_AUTOINSTALL", "false")
            from ultralytics import YOLO
            self.network = YOLO(str(weights))
        elif kind != "baseline":
            raise ValueError(f"Unsupported encoder: {kind}")

    def encode(self, frames):
        if self.kind == "clip":
            import torch
            batches = []
            with torch.inference_mode():
                for start in range(0, len(frames), 32):
                    pixels = np.stack([np.asarray(self.transform(f)) for f in frames[start:start+32]])
                    batch = torch.from_numpy(pixels).to(self.device).permute(0,3,1,2).float()
                    batch = (batch.div_(255.) - self.mean) / self.std
                    with torch.autocast("cuda", enabled=self.device.type == "cuda"):
                        embedding = self.network(batch)
                    batches.append(torch.nn.functional.normalize(embedding.float(), dim=1).cpu().numpy())
            return np.concatenate(batches)
        if self.kind == "baseline":
            return np.stack([appearance_features(frame) for frame in frames])
        batches = []
        for start in range(0, len(frames), 16):
            images = frames[start:start + 16]
            embeddings = self.network.embed(images, imgsz=224, device=self.device, verbose=False)
            batches.extend(x.detach().cpu().numpy().ravel() for x in embeddings)
        features = np.asarray(batches, dtype=np.float32)
        if features.ndim != 2 or len(features) != len(frames) or not np.isfinite(features).all():
            raise ValueError("Encoder produced invalid frame embeddings.")
        return features


def frame_scores(features, arrays):
    logits = ((features - arrays["mean"]) / arrays["scale"]) @ arrays["coef"].T + arrays["intercept"]
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=1, keepdims=True)


def pool_scores(scores):
    # Focus on the highest-risk quarter so a short sequence contributes to the decision.
    count = max(1, math.ceil(len(scores) / 4))
    indices = np.argsort(scores[:, 0], kind="stable")[:count]
    return scores[indices].mean(axis=0)


def classify(scores, threshold):
    if 1 - scores[0] < threshold:
        return 0
    return 1 + int(np.argmax(scores[1:]))


def segment_scores(timestamps, duration, scores, threshold):
    """Put boundaries halfway between adjacent observations (estimates, not annotations)."""
    boundaries = np.r_[0., (timestamps[1:] + timestamps[:-1]) / 2, duration]
    segments = []
    for index, row in enumerate(scores):
        category = classify(row, threshold)
        if not category:
            continue
        start, end = float(boundaries[index]), float(boundaries[index + 1])
        label, score = LABELS[category], float(row[category])
        if segments and segments[-1]["label"] == label and segments[-1]["end_seconds"] == start:
            segments[-1]["end_seconds"] = end
            segments[-1]["score"] = max(segments[-1]["score"], score)
        else:
            segments.append(dict(start_seconds=start, end_seconds=end, label=label, score=score))
    return segments


def load_model(model_path):
    path = Path(model_path).resolve()
    if not path.is_file():
        raise ValueError(f"Trained model missing: {path}")
    with np.load(path, allow_pickle=False) as weights:
        metadata = json.loads(str(weights["metadata"]))
        arrays = {key: weights[key] for key in ("coef", "intercept", "mean", "scale")}
    if metadata["feature_version"] != FEATURE_VERSION or tuple(metadata["labels"]) != LABELS:
        raise ValueError("Unsupported classifier format.")
    if metadata["encoder"] in {"clip", "yolo"}:
        checkpoint = path.parent / metadata["weights_file"]
        if not checkpoint.is_file() or sha256(checkpoint) != metadata["weights_sha256"]:
            raise ValueError("The classifier's companion encoder is missing or has changed.")
    else:
        checkpoint = None
    device = os.getenv("SCREENING_DEVICE") or "cpu"
    if metadata["encoder"] == "clip" and "SCREENING_DEVICE" not in os.environ:
        import torch
        device = "0" if torch.cuda.is_available() else "cpu"
    return metadata, arrays, FrameEncoder(metadata["encoder"], checkpoint, device)


@lru_cache(maxsize=2)
def _cached_model(path, modification_ns):
    return load_model(path)


def screen_video(video_path, model_path):
    start = time.perf_counter()
    path = Path(model_path).resolve()
    if not path.is_file():
        raise ValueError(f"Trained model missing: {path}")
    config, arrays, encoder = _cached_model(path, path.stat().st_mtime_ns)
    frames, stamps, duration, step = sample_frames(video_path, config["sample_interval"], config["max_frames"])
    scores = frame_scores(encoder.encode(frames), arrays)
    pooled = pool_scores(scores)
    label = LABELS[classify(pooled, config["threshold"])]
    segments = segment_scores(stamps, duration, scores, config["threshold"])
    review = label != "safe" or bool(segments)
    return {
        "label": label, "scores": dict(zip(LABELS, map(float, pooled))), "segments": segments,
        "duration_seconds": duration, "sample_interval_seconds": step, "frames_sampled": len(frames),
        "review_recommended": review, "encoder": config["encoder"],
        "age_guidance": ("Review flagged content before showing it to younger viewers." if review else
                         "No visual flag at the selected threshold; suitability is unverified."),
        "processing_seconds": time.perf_counter() - start,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Screen a local clip using a trained classifier.")
    parser.add_argument("video")
    parser.add_argument("--model", type=Path, default=PROJECT / "models/screening.npz")
    args = parser.parse_args()
    try:
        # Keep framework startup messages separate from the machine-readable report.
        with contextlib.redirect_stdout(sys.stderr):
            result = screen_video(args.video, args.model)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"Screening failed: {exc}\n")
