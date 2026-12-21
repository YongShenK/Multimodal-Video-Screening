"""Fit and lock a clip classifier on train/validation, then evaluate the lock once on test."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from cache_text import VERSION
from external_eval import save_json
from model import LABELS, PROJECT, frame_scores, pool_scores, sha256
from modality_study import apply_fusion, fit_offset_head, measurements, paired_difference
from train import atomic_npz
from video_head import clip_probabilities, describe, kernel, mix, transform

KINDS = ("mean", "distribution")
BLENDS = (0.25, 0.5, 0.75, 1.0)
LINEAR_C = (0.5, 4.0)
RBF_SETTINGS = ((0.5, 0.03), (0.5, 0.2), (1.5, 0.03), (1.5, 0.2))
TEXT_BLENDS = (0.0, 0.25, 0.5, 0.75, 1.0)


def read_inputs(project, requested):
    model_path = project / "models/clip.npz"
    with np.load(model_path, allow_pickle=False) as f:
        cfg = json.loads(str(f["metadata"]))
        arrays = {k: f[k] for k in ("coef", "intercept", "mean", "scale")}
    manifest = project / "data/manifest.csv"
    if (
        cfg["manifest_sha256"] != sha256(manifest)
        or cfg["encoder"] != "clip"
        or cfg["limit_per_class"]
    ):
        raise ValueError("Expected the matching full frozen CLIP model and data manifest.")
    reference = json.loads((project / "models/clip.metrics.json").read_text(encoding="utf-8"))
    if reference["model_sha256"] != sha256(model_path):
        raise ValueError("Frame-model provenance mismatch.")
    bad = {r["sha256"] for r in reference["unreadable_videos"]}
    features = (
        project
        / "data/features"
        / (
            f"v{cfg['feature_version']}-clip-{cfg['weights_sha256'][:16]}-"
            f"{cfg['sample_interval']:g}s-{cfg['max_frames']}f"
        )
    )
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in requested and r["sha256"] not in bad]
    data = {}
    for s in requested:
        subset = sorted((r for r in rows if r["split"] == s), key=lambda r: r["sha256"])
        x, p, text = [], [], []
        for r in subset:
            with np.load(features / (r["sha256"] + ".npz"), allow_pickle=False) as f:
                e = f["features"]
            x.append(describe(e))
            p.append(pool_scores(frame_scores(e, arrays)))
            with np.load(
                project / "data/text-features" / VERSION / (r["sha256"] + ".npz"),
                allow_pickle=False,
            ) as f:
                text.append(np.r_[f["speech"], f["ocr"]])
        data[s] = {
            "ids": [r["sha256"] for r in subset],
            "y": np.array([LABELS.index(r["label"]) for r in subset]),
            "x": np.array(x),
            "p": np.array(p),
            "text": np.array(text),
        }
    return cfg, data


def classify_many(p, threshold):
    return np.where(1 - p[:, 0] < threshold, 0, 1 + np.argmax(p[:, 1:], axis=1))


def f1(y, p):
    m = np.bincount(4 * y + p, minlength=16).reshape(4, 4)
    return float((2 * np.diag(m) / np.maximum(1, m.sum(0) + m.sum(1))).mean())


def project_scores(dataset, head):
    if not float(head["blend"]):
        return dataset["p"]
    xx = transform(dataset["x"], head["mean"], head["scale"], str(head["kind"]))
    return mix(dataset["p"], clip_probabilities(xx, head), float(head["blend"]))


def text_scores(p, dataset, fit, mode):
    x = dataset["text"][:, :772] if mode == "speech" else dataset["text"]
    return np.asarray([apply_fusion(q, row, fit) for q, row in zip(p, x)])


def fit_all(project, output):
    output.mkdir(parents=True, exist_ok=True)
    cfg, data = read_inputs(project, ("train", "val"))
    train, val = data["train"], data["val"]
    prior_threshold = float(cfg["threshold"])
    thresholds = sorted(set([prior_threshold, 0.35, 0.45, 0.5, 0.55, 0.65]))
    base = sha256(project / "models/clip.npz")
    provenance = dict(
        base_model_sha256=base,
        manifest_sha256=cfg["manifest_sha256"],
        encoder_sha256=cfg["weights_sha256"],
    )
    mean, scale = train["x"].mean(0), train["x"].std(0)
    scale = np.maximum(scale, 1e-5)
    records = []
    initial_f1 = f1(val["y"], classify_many(val["p"], prior_threshold))
    best = (initial_f1, 0.0, 0.0)
    winner = dict(
        family="baseline", kind="mean", threshold=prior_threshold, blend=0.0, **provenance
    )
    records.append(
        dict(
            family="baseline", threshold=prior_threshold, blend=0.0, validation_macro_f1=initial_f1
        )
    )
    for kind in KINDS:
        tr = transform(train["x"], mean, scale, kind)
        vv = transform(val["x"], mean, scale, kind)
        trials = []
        for c in LINEAR_C:
            reg = LogisticRegression(C=c, max_iter=500, class_weight="balanced").fit(tr, train["y"])
            trials.append(
                (
                    {"family": "linear", "C": c},
                    {"coef": reg.coef_.astype("f"), "intercept": reg.intercept_.astype("f")},
                )
            )
        for gamma in sorted({g for g, _ in RBF_SETTINGS}):
            gram = kernel(tr, tr, gamma).astype(float)
            for g, ridge in RBF_SETTINGS:
                if g != gamma:
                    continue
                matrix = gram.copy()
                matrix.flat[:: len(tr) + 1] += ridge
                dual = solve(matrix, np.eye(4)[train["y"]], assume_a="pos").astype("f")
                trials.append(
                    (
                        {"family": "rbf", "gamma": gamma, "ridge": ridge},
                        {"centers": tr, "dual": dual},
                    )
                )
        for spec, arrays in trials:
            candidate = dict(kind=kind, mean=mean, scale=scale, **spec, **arrays)
            probs = clip_probabilities(vv, candidate)
            for blend in BLENDS:
                mixed = mix(val["p"], probs, blend)
                for threshold in thresholds:
                    point = f1(val["y"], classify_many(mixed, threshold))
                    key = (point, -blend, -abs(threshold - prior_threshold))
                    records.append(
                        dict(
                            kind=kind,
                            **spec,
                            blend=blend,
                            threshold=threshold,
                            validation_macro_f1=point,
                        )
                    )
                    if key > best:
                        best = key
                        winner = dict(**candidate, **provenance, threshold=threshold, blend=blend)
        print(f"Validated {kind} candidates, current macro F1 {best[0]:.5f}", flush=True)
    artifact = output / "video-head.npz"
    atomic_npz(artifact, **winner)
    visual_hash = sha256(artifact)
    projected = {s: project_scores(ds, winner) for s, ds in data.items()}
    threshold = float(winner["threshold"])
    heads = {}
    for mode in ("speech", "all"):
        z = train["text"][:, :772] if mode == "speech" else train["text"]
        fit = fit_offset_head(z, train["y"], projected["train"])
        candidates = []
        for weight in TEXT_BLENDS:
            fit["weight"] = weight
            point = f1(
                val["y"], classify_many(text_scores(projected["val"], val, fit, mode), threshold)
            )
            candidates.append(dict(weight=weight, validation_macro_f1=point))
        best_text = max(candidates, key=lambda r: (r["validation_macro_f1"], -r["weight"]))
        fit["weight"] = best_text["weight"]
        dest = output / f"video-fusion-{mode}.npz"
        atomic_npz(
            dest,
            **fit,
            model_sha256=base,
            video_head_sha256=visual_hash,
            text_version=VERSION,
            mode=mode,
        )
        heads[mode] = dict(sha256=sha256(dest), selected=best_text, candidates=candidates)
    selected = {
        k: winner[k]
        for k in ("family", "kind", "blend", "threshold", "C", "gamma", "ridge")
        if k in winner
    }
    lock = dict(
        **provenance,
        video_head_sha256=visual_hash,
        selected=selected,
        validation_macro_f1=best[0],
        existing_validation_macro_f1=initial_f1,
        n_train=len(train["y"]),
        n_val=len(val["y"]),
        text_heads=heads,
        selection_rule="Maximum validation macro F1. Ties favour the smaller learned blend, then the threshold nearest the existing visual model's. Exact remaining ties use listed candidate order.",
        clip_features="Per-video frame-embedding mean, per-coordinate standard deviation and mean absolute consecutive-frame change. Standardised on training clips; each block L2-normalised. Distribution concatenates blocks with squared weights .7/.2/.1.",
        candidates=records,
    )
    save_json(output / "video-head.lock.json", lock)
    print(
        json.dumps(
            dict(
                selected=selected,
                prior=initial_f1,
                validation=best[0],
                text={m: h["selected"] for m, h in heads.items()},
            )
        ),
        flush=True,
    )


def evaluate(project, output, split="test"):
    lock_path = output / "video-head.lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if sha256(output / "video-head.npz") != lock["video_head_sha256"]:
        raise ValueError("Visual classifier changed since validation.")
    cfg, sets = read_inputs(project, (split,))
    d = sets[split]
    if (
        cfg["manifest_sha256"] != lock["manifest_sha256"]
        or sha256(project / "models/clip.npz") != lock["base_model_sha256"]
    ):
        raise ValueError("The data manifest or original classifier differs from the lock.")
    with np.load(output / "video-head.npz", allow_pickle=False) as f:
        head = {k: f[k] for k in f.files}
    probs = {"frames": project_scores(d, head)}
    for mode in ("speech", "all"):
        path = output / f"video-fusion-{mode}.npz"
        if sha256(path) != lock["text_heads"][mode]["sha256"]:
            raise ValueError("Text classifier changed since validation.")
        with np.load(path, allow_pickle=False) as f:
            probs[mode] = text_scores(probs["frames"], d, f, mode)
    pred = {m: classify_many(p, float(head["threshold"])) for m, p in probs.items()}
    rows = [
        dict(
            sha256=digest,
            actual=LABELS[d["y"][i]],
            predicted={m: LABELS[int(y[i])] for m, y in pred.items()},
            scores={m: dict(zip(LABELS, map(float, p[i]))) for m, p in probs.items()},
        )
        for i, digest in enumerate(d["ids"])
    ]
    if split == "val":
        if len(rows) != lock["n_val"] or len(set(d["ids"])) != len(rows):
            raise ValueError("Validation clip membership or count disagrees with the lock.")
        expected = {"frames": lock["validation_macro_f1"]}
        expected.update(
            {m: lock["text_heads"][m]["selected"]["validation_macro_f1"] for m in ("speech", "all")}
        )
        for m, labels in pred.items():
            if not np.isclose(f1(d["y"], labels), expected[m], atol=1e-12, rtol=0):
                raise ValueError(f"{m} validation macro F1 differs from the locked selection.")
        save_json(output / "video-head.val.json", rows)
        print(
            f"Exported {len(rows)} validation clips. All three validation macro F1 values match the lock."
        )
        return
    previous = {
        r["sha256"]: r
        for r in json.loads(
            (project / "models/ablation.predictions.json").read_text(encoding="utf-8")
        )
    }
    if set(previous) != set(d["ids"]) or any(
        previous[k]["actual"] != LABELS[y] for k, y in zip(d["ids"], d["y"])
    ):
        raise ValueError("Prior benchmark has a different held-out population.")
    measurements_by_mode = {}
    for m in pred:
        old = np.array([LABELS.index(previous[k]["predicted"][m]) for k in d["ids"]])
        new = pred[m]
        measurements_by_mode[m] = dict(
            test=measurements(d["y"], new),
            previous=measurements(d["y"], old),
            paired_delta_vs_previous=paired_difference(d["y"], old, new),
            paired_delta_vs_new_frames=paired_difference(d["y"], pred["frames"], new),
            corrected=int(sum((old != d["y"]) & (new == d["y"]))),
            worsened=int(sum((old == d["y"]) & (new != d["y"]))),
        )
    save_json(output / "video-head.test.json", rows)
    metrics = {k: v for k, v in lock.items() if k != "candidates"}
    metrics.update(
        lock_sha256=sha256(lock_path),
        modes=measurements_by_mode,
        labels=LABELS,
        n_test=len(rows),
        bootstrap="2,000 paired stratified clip resamples within true class, fixed seed 2026; percentile intervals conditional on this benchmark.",
    )
    save_json(output / "video-head.metrics.json", metrics)
    print(
        json.dumps(
            {
                m: {k: v["test"][k] for k in ("macro_f1", "accuracy")}
                for m, v in measurements_by_mode.items()
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "val", "test"))
    p.add_argument("--project", type=Path, default=PROJECT)
    p.add_argument("--output", type=Path, default=PROJECT / "models")
    args = p.parse_args()
    with threadpool_limits(4):
        if args.action == "fit":
            fit_all(args.project, args.output)
        else:
            evaluate(args.project, args.output, args.action)
