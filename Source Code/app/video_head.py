"""Inference for video-level CLIP descriptors fitted on whole-video TikHarm labels."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import softmax

from model import pool_scores


def describe(embeddings):
    x = np.asarray(embeddings, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 512 or not len(x):
        raise ValueError("Expected at least one 512-dimensional CLIP frame embedding.")
    motion = np.abs(np.diff(x, axis=0)).mean(0) if len(x) > 1 else np.zeros(x.shape[1], x.dtype)
    return np.concatenate((x.mean(0), x.std(0), motion))


def transform(descriptors, mean, scale, kind):
    z = ((descriptors - mean) / scale).reshape(-1, 3, 512)
    unit = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-8)
    if kind == "mean":
        return np.ascontiguousarray(unit[:, 0, :])
    if kind != "distribution":
        raise ValueError("Unknown clip descriptor.")
    weights = np.sqrt(np.asarray([0.7, 0.2, 0.1], dtype=z.dtype))
    return np.ascontiguousarray((unit * weights[None, :, None]).reshape(len(z), -1))


def kernel(x, centers, gamma):
    # Single-frame clips have zero motion. Retain the full squared-distance formula.
    distances = (
        np.sum(x * x, axis=1)[:, None] + np.sum(centers * centers, axis=1) - 2 * (x @ centers.T)
    )
    return np.exp(-gamma * np.maximum(distances, 0.0))


def clip_probabilities(x, bundle):
    if str(bundle["family"]) == "linear":
        return softmax(x @ bundle["coef"].T + bundle["intercept"], axis=1)
    k = kernel(x, bundle["centers"], float(bundle["gamma"]))
    return softmax((k @ bundle["dual"]) / 0.15, axis=1)


def mix(visual, clip, weight):
    return (1.0 - weight) * visual + weight * clip


@lru_cache(maxsize=3)
def _load(path, modified):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def load_video_head(path, base_model_sha256):
    path = Path(path).resolve()
    model = _load(path, path.stat().st_mtime_ns)
    if str(model["base_model_sha256"]) != base_model_sha256:
        raise ValueError("The video classifier was fitted for a different frame model.")
    return model


def predict_visual(embeddings, frame_scores, bundle):
    pooled = pool_scores(frame_scores)
    if float(bundle["blend"]) == 0:
        return pooled
    x = transform(describe(embeddings)[None], bundle["mean"], bundle["scale"], str(bundle["kind"]))
    p = clip_probabilities(x, bundle)[0]
    return mix(pooled, p, float(bundle["blend"]))
