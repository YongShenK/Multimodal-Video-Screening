"""Paired video-level ablation with frozen visual predictions and a regularized text residual."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import av
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from cache_text import ordered_rows, VERSION
from model import LABELS, PROJECT, classify, frame_scores, pool_scores, sha256
from train import atomic_npz


def modality_vector(text, mode):
    from text_branch import score_features

    sources = ["speech"] if mode == "speech" else ["speech", "ocr"]
    return np.concatenate(
        [np.r_[text["embeddings"][s], score_features(text, s)] for s in sources]
    ).astype(np.float32)


def _available(x):
    # Last coordinate of each 772-D block records whether this source yielded English text.
    return np.any(x[..., 771::772] > 0.5, axis=-1)


def apply_fusion(pooled, vector, fit):
    x = np.asarray(vector)
    if not _available(x) or float(fit["weight"]) == 0.0:
        return np.asarray(pooled)
    adjustment = ((x - fit["mean"]) / fit["scale"]) @ fit["coef"] + fit["intercept"]
    return softmax(np.log(np.clip(pooled, 1.0e-9, 1.0)) + float(fit["weight"]) * adjustment)


def fit_offset_head(x, y, visual):
    """Fit an additive adjustment to fixed visual log scores on training clips with text."""
    active = _available(x)
    x, y, visual = x[active].astype(np.float64), y[active], visual[active]
    d, k = x.shape[1], len(LABELS)
    if len(x) == 0:
        return dict(
            mean=np.zeros(d), scale=np.ones(d), coef=np.zeros((d, k)), intercept=np.zeros(k)
        )
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1.0e-6] = 1.0
    standardized = (x - mean) / scale
    offsets = np.log(np.clip(visual, 1.0e-9, 1.0))
    rows = np.arange(len(y))

    def loss(parameters):
        w, b = parameters[:-k].reshape(d, k), parameters[-k:]
        p = softmax(offsets + standardized @ w + b, axis=1)
        # Fixed ridge penalty. Model selection uses the validation split only.
        value = -np.log(np.maximum(1.0e-15, p[rows, y])).mean() + np.square(w).sum()
        p[rows, y] -= 1
        gradient = np.r_[(standardized.T @ p / len(x) + 2 * w).ravel(), p.mean(0)]
        return value, gradient

    solution = minimize(
        loss, np.zeros(d * k + k), method="L-BFGS-B", jac=True, options={"maxiter": 250}
    )
    if not solution.success:
        raise RuntimeError(f"Text residual failed to converge: {solution.message}")
    return dict(
        mean=mean, scale=scale, coef=solution.x[:-k].reshape(d, k), intercept=solution.x[-k:]
    )


def measurements(y, pred):
    report = classification_report(
        y,
        pred,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )
    return dict(
        n_videos=len(y),
        accuracy=float(accuracy_score(y, pred)),
        macro_f1=report["macro avg"]["f1-score"],
        per_class={k: report[k] for k in LABELS},
        confusion_matrix=confusion_matrix(y, pred, labels=list(range(4))).tolist(),
    )


def paired_difference(truth, baseline, other):
    def metrics(p, idx):
        matrix = np.bincount(4 * truth[idx] + p[idx], minlength=16).reshape(4, 4)
        per_class = 2 * np.diag(matrix) / np.maximum(1, matrix.sum(0) + matrix.sum(1))
        return np.array([np.trace(matrix) / len(idx), per_class.mean()])

    rng = np.random.default_rng(2026)
    strata = [np.flatnonzero(truth == i) for i in range(4)]
    delta = []
    for _ in range(2000):
        idx = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
        delta.append(metrics(other, idx) - metrics(baseline, idx))
    idx = np.arange(len(truth))
    point = metrics(other, idx) - metrics(baseline, idx)
    ci = np.percentile(delta, [2.5, 97.5], axis=0)
    return {
        k: {"delta": point[i], "ci95": ci[:, i].tolist()}
        for i, k in enumerate(("accuracy", "macro_f1"))
    }


def study(args):
    with np.load(args.model, allow_pickle=False) as model:
        cfg = json.loads(str(model["metadata"]))
        arrays = {k: model[k] for k in ("coef", "mean", "scale", "intercept")}
    if cfg["manifest_sha256"] != sha256(args.manifest):
        raise ValueError("Model and manifest hashes differ.")
    model_hash = sha256(args.model)
    visual_metrics = json.loads(args.model.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    if (
        visual_metrics.get("model_sha256", model_hash) != model_hash
        or visual_metrics["model_config"] != cfg
    ):
        raise ValueError("The visual metrics do not match the supplied model.")
    skips = {r["sha256"] for r in visual_metrics["unreadable_videos"]}
    feature_dir = (
        args.features
        / f"v{cfg['feature_version']}-{cfg['encoder']}-{cfg['weights_sha256'][:16]}-{cfg['sample_interval']:g}s-{cfg['max_frames']}f"
    )
    rows = []
    counts = Counter()
    for row in ordered_rows(args.manifest):
        key = row["split"], row["label"]
        digest = row["sha256"]
        if (args.limit_per_stratum and counts[key] >= args.limit_per_stratum) or digest in skips:
            continue
        counts[key] += 1
        with np.load(args.text_cache / VERSION / (digest + ".npz"), allow_pickle=False) as t:
            observations = json.loads(str(t["observations"]))
            coverage = json.loads(str(t["coverage"]))
            x1 = t["speech"]
            x2 = np.r_[x1, t["ocr"]]
        with np.load(feature_dir / (digest + ".npz"), allow_pickle=False) as f:
            pooled = pool_scores(frame_scores(f["features"], arrays))
            if "duration" in f:
                duration = float(f["duration"])
            else:
                # Early YOLO caches contain embeddings only.
                with av.open(str(args.manifest.parent / row["path"])) as media:
                    stream = media.streams.video[0]
                    duration = (
                        float(stream.duration * stream.time_base)
                        if stream.duration
                        else media.duration / av.time_base
                    )
        hit = Counter(
            r["source"]
            for r in observations
            if r["score"] >= 0.5 and min(duration, r["end_seconds"]) > max(0, r["start_seconds"])
        )
        rows.append(
            {
                "split": key[0],
                "label": LABELS.index(key[1]),
                "sha256": digest,
                "scores": pooled,
                "speech": x1,
                "all": x2,
                "coverage": coverage,
                "speech_flags": hit["speech"],
                "ocr_flags": hit["ocr"],
            }
        )
    sets = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    y = {s: np.array([r["label"] for r in group]) for s, group in sets.items()}
    visual = {s: np.array([r["scores"] for r in group]) for s, group in sets.items()}
    for s in sets:
        if len(np.unique(y[s])) != 4:
            raise ValueError(f"All four classes must be available on {s}.")
    modalities = {}
    all_scores, all_predictions = {}, {}
    args.output.mkdir(parents=True, exist_ok=True)
    for mode in ("frames", "speech", "all"):
        validation_candidates = []
        if mode == "frames":
            scores, weight = visual, 0.0
        else:
            x = {s: np.array([r[mode] for r in group]) for s, group in sets.items()}
            fit = fit_offset_head(x["train"], y["train"], visual["train"])

            def predictions(s, blend):
                fit["weight"] = blend
                return np.array([apply_fusion(v, feat, fit) for v, feat in zip(visual[s], x[s])])

            for blend in (0.0, 0.25, 0.5, 0.75, 1.0):
                p = [classify(v, cfg["threshold"]) for v in predictions("val", blend)]
                validation_candidates.append(
                    dict(
                        weight=blend,
                        macro_f1=f1_score(
                            y["val"], p, labels=range(4), average="macro", zero_division=0
                        ),
                    )
                )
            weight = max(validation_candidates, key=lambda c: (c["macro_f1"], -c["weight"]))[
                "weight"
            ]
            scores = {s: predictions(s, weight) for s in ("val", "test")}
            atomic_npz(
                args.output / f"fusion-{mode}.npz",
                **fit,
                mode=mode,
                model_sha256=model_hash,
                text_version=VERSION,
                manifest_sha256=cfg["manifest_sha256"],
            )
        metrics = {"weight": weight}
        if validation_candidates:
            metrics["validation_candidates"] = validation_candidates
        for s, name in (("val", "validation"), ("test", "test")):
            pred = np.array([classify(v, cfg["threshold"]) for v in scores[s]])
            metrics[name] = measurements(y[s], pred)
            if mode == "frames" and not args.limit_per_stratum:
                reference = visual_metrics[name]
                if (
                    metrics[name]["n_videos"] != reference["n_videos"]
                    or metrics[name]["confusion_matrix"]
                    != reference["confusion_matrix_actual_by_predicted"]
                ):
                    raise ValueError(
                        f"Frame-only ablation did not reproduce the reference {name} set."
                    )
            if s == "test":
                all_scores[mode] = scores[s]
                all_predictions[mode] = pred
        metrics["paired_delta_vs_frames"] = paired_difference(
            y["test"], all_predictions["frames"], all_predictions[mode]
        )
        modalities[mode] = metrics
    testrows = []
    for i, r in enumerate(sets["test"]):
        testrows.append(
            dict(
                sha256=r["sha256"],
                actual=LABELS[r["label"]],
                predicted={m: LABELS[int(p[i])] for m, p in all_predictions.items()},
                scores={m: dict(zip(LABELS, map(float, p[i]))) for m, p in all_scores.items()},
                text_flag=bool(r["ocr_flags"] or r["speech_flags"]),
                speech_flags=r["speech_flags"],
                ocr_flags=r["ocr_flags"],
                coverage=r["coverage"],
            )
        )
    result = {
        "subset": (
            "full"
            if not args.limit_per_stratum
            else f"deterministic first {args.limit_per_stratum} per split and class"
        ),
        "split_counts": {s: len(g) for s, g in sets.items()},
        "model_sha256": model_hash,
        "manifest_sha256": cfg["manifest_sha256"],
        "label_order": LABELS,
        "text_version": VERSION,
        "visual_threshold": cfg["threshold"],
        "modes": modalities,
        "prespecified_blends": [0, 0.25, 0.5, 0.75, 1],
        "selection": "Ridge offset head trained only on training clips with recognized English. Blend selected on validation macro F1, ties favour lower text weight. Frozen visual threshold for all modes.",
        "bootstrap": "2,000 paired bootstrap resamples within test class, seed 2026. Percentile intervals condition on this test set and fitted pipelines.",
        "coverage": {
            s: {src: dict(Counter(r["coverage"][src] for r in g)) for src in ("speech", "ocr")}
            for s, g in sets.items()
        },
    }
    for name, document in (("metrics", result), ("predictions", testrows)):
        (args.output / f"ablation.{name}.json").write_text(
            json.dumps(document, indent=2), encoding="utf-8"
        )
    print(
        json.dumps(
            {
                m: {"test": v["test"]["macro_f1"], "weight": v["weight"]}
                for m, v in modalities.items()
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=PROJECT / "data/manifest.csv")
    p.add_argument("--model", type=Path, default=PROJECT / "models/clip.npz")
    p.add_argument("--features", type=Path, default=PROJECT / "data/features")
    p.add_argument("--text-cache", type=Path, default=PROJECT / "data/text-features")
    p.add_argument("--limit-per-stratum", type=int, default=0)
    p.add_argument("--output", type=Path, default=PROJECT / "models")
    args = p.parse_args()
    if args.limit_per_stratum < 0 or (
        args.limit_per_stratum and args.output.resolve() == (PROJECT / "models").resolve()
    ):
        p.error("Use a separate output folder for an interim capped study.")
    with threadpool_limits(limits=3):
        study(args)
