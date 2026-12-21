"""Independently test a frozen TikHarm visual classifier on the RLVS violence labels."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from zipfile import ZipFile

import av
import numpy as np
from scipy.stats import rankdata

from model import screen_video, sha256

PROJECT = Path(__file__).resolve().parent
REF = "mohamedmustafa/real-life-violence-situations-dataset"
VERSION = 1
URL = f"https://www.kaggle.com/datasets/{REF}"
ARCHIVE_BYTES = 3847870446
ARCHIVE_SHA256 = "4fb2933dae16cf10ec441d7165fb8e31fc64676493fe8f66c55e359e1c211c74"
FOLDERS = {"Violence": "violence", "NonViolence": "nonviolence"}
FP_VERSION = 1
# This original v1 index was distributed before cold-build verification receipts.
RELEASE_INDEX = "7e1b4ff1ca96b4e20aa8a2f7ca7efdbb814948629349ff5ed5d57e413c1a12af"


def save_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def get_archive(data):
    data.mkdir(parents=True, exist_ok=True)
    result = data / "rlvs-v1.zip"
    partial = data / "rlvs-v1.zip.part"
    if not result.exists():
        if not partial.exists() or partial.stat().st_size != ARCHIVE_BYTES:
            subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "4",
                            "--connect-timeout", "30", "--continue-at", "-", "--output", str(partial),
                            f"https://api.kaggle.com/v1/datasets/download/{REF}?datasetVersionNumber={VERSION}"],
                           check=True)
        if partial.stat().st_size != ARCHIVE_BYTES:
            raise ValueError("Incomplete pinned RLVS archive.")
        partial.replace(result)
    if result.stat().st_size != ARCHIVE_BYTES:
        raise ValueError("Unexpected archive size for RLVS version 1.")
    return result


def fingerprints(path):
    """Three aligned, 64-bit difference hashes and mean RGB triplets of each clip."""
    try:
        with av.open(str(path), options={"protocol_whitelist": "file,pipe"}) as video:
            stream = video.streams.video[0]
            stream.codec_context.thread_count = 1
            if stream.duration is None or stream.time_base is None:
                return None
            duration = float(stream.duration * stream.time_base)
            if not math.isfinite(duration) or duration <= 0:
                return None
            marks = []
            for fraction in (.1, .5, .9):
                target = int((stream.start_time or 0) + stream.duration * fraction)
                video.seek(target, stream=stream, backward=True)
                frame = next((f for f in video.decode(stream) if f.pts is not None and f.pts >= target), None)
                if frame is None:
                    return None
                rgb = frame.reformat(width=9, height=8, format="rgb24",
                                     interpolation="AREA").to_ndarray().astype(float)
                grey = rgb @ [0.299, 0.587, 0.114]
                bits = int.from_bytes(np.packbits(grey[:, 1:] > grey[:, :-1]).tobytes(), "big")
                marks.append([bits, *rgb.mean(axis=(0, 1)).round().astype(int).tolist()])
            return [duration, marks]
    except (av.FFmpegError, OSError, ValueError, IndexError, StopIteration):
        return None


def looks_like_copy(a, b):
    if a is None or b is None or abs(a[0] - b[0]) > max(.25, min(a[0], b[0]) * .02):
        return False
    return all((x[0] ^ y[0]).bit_count() <= 3 and max(abs(i-j) for i,j in zip(x[1:],y[1:])) <= 8
               for x,y in zip(a[1], b[1]))


def reference_fingerprints(train_manifest, data, workers):
    with train_manifest.open(encoding="utf-8-sig", newline="") as stream:
        refs = list(csv.DictReader(stream))
    if not refs or any(len(r.get("sha256","")) != 64 for r in refs):
        raise ValueError("Expected a nonempty TikHarm manifest with SHA-256 hashes.")
    signature = sha256(train_manifest)
    cache = data / f"reference-fp-v{FP_VERSION}-{signature}.json"
    receipt = cache.with_suffix(".verified.json")
    def index_digest(items):
        raw = json.dumps(items, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        return hashlib.sha256(raw).hexdigest()
    def usable(value):
        if not isinstance(value, list) or len(value) != 2:
            return False
        duration, marks = value
        return (isinstance(duration, (int, float)) and math.isfinite(duration) and duration > 0
                and isinstance(marks, list) and len(marks) == 3
                and all(isinstance(m, list) and len(m) == 4 and type(m[0]) is int
                        and 0 <= m[0] < 2**64 and all(type(v) is int and 0 <= v <= 255 for v in m[1:])
                        for m in marks))
    if cache.is_file():
        items = json.loads(cache.read_text(encoding="utf-8"))
        if not isinstance(items, dict) or set(items) != {r["sha256"] for r in refs}:
            raise ValueError("Reference fingerprint cache does not match the TikHarm manifest.")
        present = [value for value in items.values() if value is not None]
        if present and all(usable(value) for value in present):
            if len(present) == len(items):
                return signature, items
            digest = index_digest(items)
            if digest == RELEASE_INDEX or (receipt.is_file() and
                    json.loads(receipt.read_text(encoding="utf-8")) == {"manifest": signature, "index": digest}):
                return signature, items
        # A legacy null can mean a file was missing. Rebuild from verified media.
    if any(not (train_manifest.parent / row["path"]).is_file() for row in refs):
        raise ValueError("The reference index needs repair and the full TikHarm source is unavailable. "
                         "Restore the verified fingerprint index or the complete original dataset.")
    def fp_entry(row):
        source = train_manifest.parent / row["path"]
        if sha256(source) != row["sha256"]:
            raise ValueError("A reference video differs from the manifest. Restore the pinned dataset.")
        return row["sha256"], fingerprints(source)
    print(f"Fingerprinting {len(refs)} TikHarm clips for external overlap screening.", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        values = dict(pool.map(fp_entry, refs))
    if not any(value is not None for value in values.values()):
        raise ValueError("No reference clips yielded usable fingerprints. The overlap check cannot run.")
    save_json(cache, values)
    if any(value is None for value in values.values()):
        save_json(receipt, {"manifest": signature, "index": index_digest(values)})
    return signature, values


def overlap_exclusions(selected, prints, refs):
    """Remove linked duplicates, conflicting labels and possible training overlap before scoring."""
    rejected, parents = {}, list(range(len(selected)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    readable_refs = [v for v in refs.values() if v is not None]
    for i, (r, fp) in enumerate(zip(selected, prints)):
        if r["sha256"] in refs:
            rejected[i] = "exact_tikharm_overlap"
        elif fp is None:
            rejected[i] = "external_fingerprint_unavailable"
        elif any(looks_like_copy(fp, other) for other in readable_refs):
            rejected[i] = "likely_tikharm_copy"
        for j in range(i):
            if r["sha256"] == selected[j]["sha256"] or looks_like_copy(fp, prints[j]):
                parents[root(i)] = root(j)
    linked = defaultdict(list)
    for i in range(len(selected)):
        linked[root(i)].append(i)
    for group in linked.values():
        if len(group) < 2:
            continue
        if any(i in rejected for i in group):
            for i in group:
                rejected.setdefault(i, "linked_to_excluded_clip")
        elif len({selected[i]["truth"] for i in group}) > 1:
            rejected.update({i:"conflicting_external_duplicates" for i in group})
        else:
            rejected.update({i:"external_duplicate" for i in sorted(group)[1:]})
    return rejected


def prepare(args):
    archive = get_archive(args.data)
    source_hash = sha256(archive)
    if source_hash != ARCHIVE_SHA256:
        raise ValueError("RLVS archive SHA-256 differs from the pinned benchmark release.")
    groups = defaultdict(list)
    with ZipFile(archive) as z:
        for name in z.namelist():
            p = PurePosixPath(name)
            if (len(p.parts) == 3 and p.parts[0] == "Real Life Violence Dataset"
                    and p.suffix.lower() in {".mp4", ".avi"} and p.parent.name in FOLDERS):
                groups[FOLDERS[p.parent.name]].append(name)
        if {k: len(v) for k,v in groups.items()} != {"violence": 1000, "nonviolence": 1000}:
            raise ValueError("RLVS release has an unexpected class layout.")
        selected = []
        for label, names in sorted(groups.items()):
            rank = lambda name: hashlib.sha256(f"{args.seed}|{name}".encode()).digest()
            for name in sorted(names, key=rank)[:args.per_class]:
                # The archive path stays opaque outside the private data folder.
                clip_id = hashlib.sha256(name.encode()).hexdigest()
                rel = f"clips/{clip_id}{PurePosixPath(name).suffix.lower()}"
                path = args.data / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".part")
                with z.open(name) as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                tmp.replace(path)
                selected.append({"id": clip_id, "truth": label, "path": rel, "sha256": sha256(path)})

    digest, refs = reference_fingerprints(args.tikharm, args.data, args.workers)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        prints = list(pool.map(lambda r: fingerprints(args.data / r["path"]), selected))

    rejected = overlap_exclusions(selected, prints, refs)
    clean = [r for i, r in enumerate(selected) if i not in rejected]
    manifest = args.data / "holdout.csv"
    tmp = manifest.with_suffix(".part")
    with tmp.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=("id","truth","path","sha256"))
        writer.writeheader()
        writer.writerows(clean)
    tmp.replace(manifest)
    metadata = {"dataset":"Real Life Violence Situations", "dataset_version":VERSION, "source_url":URL,
                "source_license_as_listed":"Data files © Original Authors", "archive_sha256":source_hash,
                "archive_bytes":ARCHIVE_BYTES, "seed":args.seed, "requested_per_class":args.per_class,
                "sampling":"Lowest SHA-256(seed|publisher archive path) in each original class, before inference.",
                "source_tree":"Canonical top-level Real Life Violence Dataset/ tree. A duplicate nested tree in the release is excluded. Both MP4 and AVI clips are eligible.",
                "population":{"violence":1000,"nonviolence":1000},
                "selected":len(selected), "eligible":len(clean), "eligibility_by_class":dict(Counter(r["truth"] for r in clean)),
                "exclusions":dict(Counter(rejected.values())), "tikharm_manifest_sha256":digest,
                "tikharm_reference_videos":len(refs), "reference_videos_fingerprinted":sum(v is not None for v in refs.values()),
                "overlap_check":"Exact bytes and probable re-encodes compared against every indexed TikHarm split and within the sample. Similar durations (within max(0.25s, 2%)), three matching dHashes (Hamming <=3) and RGB means (each channel difference <=8) at 10%, 50% and 90%. Edits, crops, shared source events and pretraining overlap may remain.",
                "holdout_manifest_sha256":sha256(manifest), "fingerprint_version":FP_VERSION}
    save_json(args.data / "holdout.json", metadata)
    print(json.dumps(metadata, indent=2), flush=True)


def wilson(num, den):
    if den == 0:
        return None
    z = 1.95996398454
    p = num / den
    mid = (p + z*z/(2*den)) / (1 + z*z/den)
    half = z * math.sqrt(p*(1-p)/den + z*z/(4*den*den)) / (1 + z*z/den)
    return [max(0,mid-half), min(1,mid+half)]


def paired_change(baseline, current, holdout_hash):
    previous = json.loads(baseline.read_text(encoding="utf-8"))
    if previous["holdout_manifest_sha256"] != holdout_hash or previous["task"] != "violence_proxy":
        raise ValueError("Baseline comparison requires the same external sample and proxy task.")
    prior_file = baseline.with_name(baseline.stem + ".predictions.json")
    records = json.loads(prior_file.read_text(encoding="utf-8"))["predictions"]
    old = {r["id"]:r for r in records}
    if len(old) != len(records) or set(old) != {r["id"] for r in current}:
        raise ValueError("Paired comparison requires equal scored clip IDs.")
    if any(old[r["id"]]["truth"] != r["truth"] for r in current):
        raise ValueError("Conflicting ground truth for external model comparison.")
    truth = np.array([r["truth"] == "violence" for r in current])
    prior_correct = (np.array([old[r["id"]]["label"] == "harmful" for r in current]) == truth)
    now_correct = (np.array([r["label"] == "harmful" for r in current]) == truth)
    change = paired_accuracy(truth, prior_correct, now_correct)
    return {"baseline_model_sha256":previous["model_sha256"], **change}


def paired_accuracy(truth, prior_correct, now_correct):
    """Bootstrap change in accuracy while preserving matched IDs and class sizes."""
    delta = np.asarray(now_correct, int) - np.asarray(prior_correct, int)
    seed, draws = 20261126, 4000
    rng = np.random.default_rng(seed)
    strata = [np.where(truth == value)[0] for value in (False, True)]
    samples = [rng.choice(delta[idx], (draws,len(idx)), replace=True).sum(axis=1) for idx in strata]
    changes = (samples[0] + samples[1]) / len(delta)
    return {"accuracy_delta":float(delta.mean()),
            "delta_95":np.quantile(changes,[.025,.975]).tolist(),
            "wrong_to_right":int((delta==1).sum()), "right_to_wrong":int((delta==-1).sum()),
            "method":"Paired percentile bootstrap per clip within source class.","seed":seed,"draws":draws}


def evaluate(args):
    meta = json.loads((args.data / "holdout.json").read_text(encoding="utf-8"))
    manifest = args.data / "holdout.csv"
    if sha256(manifest) != meta["holdout_manifest_sha256"]:
        raise ValueError("External sample changed. Re-run prepare.")
    with manifest.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != meta["eligible"]:
        raise ValueError("External sample count disagrees with holdout metadata.")
    with np.load(args.model, allow_pickle=False) as bundle:
        config = json.loads(str(bundle["metadata"]))
    weights_file = config.get("weights_file")
    encoder_hash = sha256(args.model.parent / weights_file) if weights_file else None
    model_hash = sha256(args.model)
    preds, failures = [], []
    for i, row in enumerate(rows, 1):
        clip = args.data / row["path"]
        if sha256(clip) != row["sha256"]:
            raise ValueError("An external clip changed after preparation.")
        try:
            result = screen_video(clip, args.model)
        except (ValueError, OSError, av.FFmpegError) as exc:
            failures.append({"id":row["id"], "truth":row["truth"], "error":type(exc).__name__})
            continue
        preds.append({"id":row["id"], "truth":row["truth"], "label":result["label"],
                      "harmful_score":result["scores"]["harmful"], "scores":result["scores"]})
        if i % 50 == 0:
            print(f"Screened {i}/{len(rows)} external clips.", flush=True)
    if sha256(args.model) != model_hash:
        raise ValueError("Classifier changed during evaluation.")
    truth = np.array([r["truth"] == "violence" for r in preds], bool)
    positive = np.array([r["label"] == "harmful" for r in preds], bool)
    p, n = int(truth.sum()), int((~truth).sum())
    if not p or not n:
        raise ValueError("Expected readable external clips from both categories.")
    tp, fp = int((truth & positive).sum()), int((~truth & positive).sum())
    fn, tn = p-tp, n-fp
    recall, spec = tp/p, tn/n
    points = np.array([r["harmful_score"] for r in preds])
    auc = (rankdata(points)[truth].sum() - p*(p+1)/2) / (p*n)
    report = {**meta, "task":"violence_proxy", "model_sha256":model_hash, "encoder_sha256":encoder_hash,
              "visual_pipeline_sha256":sha256(Path(__file__).resolve().with_name("model.py")),
              "encoder":config["encoder"], "threshold":config["threshold"], "evaluated":p+n,
              "inference_failures":len(failures), "failures_by_source_class":dict(Counter(r["truth"] for r in failures)),
              "decision":"Positive if the deployed visual classifier returns the video label harmful. All other predictions are negative for this binary proxy.",
              "training_role":"External evaluation only. No RLVS clips or labels used in fitting the classifier, selecting hyperparameters or setting the decision threshold.",
              "unit":"one source-labelled clip", "confusion":{"tp":tp,"fp":fp,"tn":tn,"fn":fn},
              "accuracy":(tp+tn)/(p+n), "balanced_accuracy":(recall+spec)/2,
              "precision":tp/(tp+fp) if tp+fp else None, "recall":recall, "specificity":spec,
              "f1":2*tp/(2*tp+fp+fn), "roc_auc_harmful_score":float(auc),
              "wilson_95":{"accuracy":wilson(tp+tn,p+n),"precision":wilson(tp,tp+fp),"recall":wilson(tp,p),
                           "specificity":wilson(tn,n)},
              "interval_interpretation":"Approximate clip-level Wilson 95% intervals. Clips from the same source or event may be correlated.",
              "labels_by_ground_truth":{label:dict(Counter(r["label"] for r in preds if r["truth"] == label))
                                        for label in ("violence","nonviolence")},
              "limitations":"Source labels cover violence only. Nonviolence can contain other sensitive content. This test does not measure four-class correctness, localisation, age suitability, or ad eligibility."}
    if args.compare_with:
        report["paired_comparison"] = paired_change(args.compare_with, preds, meta["holdout_manifest_sha256"])
    save_json(args.output.with_name(args.output.stem + ".predictions.json"), {"predictions":preds,"failures":failures})
    save_json(args.output, report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Download RLVS and freeze a stratified external holdout.")
    prep.add_argument("--tikharm", type=Path, default=PROJECT/"data/manifest.csv")
    prep.add_argument("--seed", type=int, default=20261126)
    prep.add_argument("--per-class", type=int, choices=range(1,1001), metavar="1-1000", default=200)
    prep.add_argument("--workers", type=int, choices=range(1,17), metavar="1-16", default=6)
    run = sub.add_parser("evaluate", help="Run the unchanged visual screening decision on the frozen holdout.")
    run.add_argument("--model", type=Path, default=PROJECT/"models/screening.npz")
    run.add_argument("--output", type=Path, default=PROJECT/"models/external.metrics.json")
    run.add_argument("--compare-with", type=Path, help="Optional baseline metrics on the identical RLVS holdout")
    for parser in (prep, run):
        parser.add_argument("--data", type=Path, default=PROJECT/"data/external-rlvs")
    args = ap.parse_args()
    (prepare if args.command == "prepare" else evaluate)(args)


if __name__ == "__main__":
    main()
