"""Evaluate the frozen English classifier once on the official HateXplain test split."""

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score

from prepare_text import HATE_REV, DATA_REV
from text_branch import ROOT, DEFAULT_ASSETS, THRESHOLD, score_texts


def norm(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def evaluate(data, assets):
    posts = json.loads((data / "dataset.json").read_text(encoding="utf-8"))
    split = json.loads((data / "post_id_divisions.json").read_text(encoding="utf-8"))
    ids = split["test"]
    assert len(set(ids)) == len(ids) and set(ids).isdisjoint(split["train"] + split["val"])
    texts = [" ".join(posts[i]["post_tokens"]) for i in ids]
    original = []
    for i in ids:
        counts = Counter(a["label"] for a in posts[i]["annotators"])
        label, n = counts.most_common(1)[0]
        if n <= sum(counts.values()) / 2 or label not in {"hatespeech", "offensive", "normal"}:
            raise ValueError("Invalid or tied official test majority.")
        original.append(label)
    normalized_test = [norm(text) for text in texts]
    normalized_train = {norm(" ".join(posts[i]["post_tokens"])) for i in split["train"]}
    with (data / "dynahate-comparison.csv").open(encoding="utf-8-sig", newline="") as source:
        dynarows = [
            r
            for r in csv.DictReader(source)
            if r["split"] == "train" and r["round.base"] in {"1", "2", "3"}
        ]
    normalized_dyna = {norm(r["text"]) for r in dynarows}
    scores, _ = score_texts(texts, assets)
    y = [int(label == "hatespeech") for label in original]
    pred = [int(s >= THRESHOLD) for s in scores]
    per_class = classification_report(
        y, pred, labels=[0, 1], target_names=["non_hate", "hate"], output_dict=True, zero_division=0
    )
    return {
        "dataset": "HateXplain",
        "dataset_revision": DATA_REV,
        "split": "official test",
        "split_sizes": {k: len(v) for k, v in split.items()},
        "n_test": len(y),
        "raw_label_counts": dict(Counter(original)),
        "label_mapping": {"hatespeech": "hate", "offensive": "non_hate", "normal": "non_hate"},
        "label_method": "Majority of the original three-way annotator votes followed by binary mapping.",
        "model": "facebook/roberta-hate-speech-dynabench-r4-target",
        "model_revision": HATE_REV,
        "threshold": THRESHOLD,
        "threshold_source": "Predefined 0.5. No HateXplain fitting or tuning.",
        "accuracy": per_class["accuracy"],
        "macro_f1": per_class["macro avg"]["f1-score"],
        "precision": per_class["hate"]["precision"],
        "recall": per_class["hate"]["recall"],
        "f1": per_class["hate"]["f1-score"],
        "average_precision": average_precision_score(y, scores),
        "class_metrics": per_class,
        "label_order": ["non_hate", "hate"],
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "overlap_audit": {
            "hatexplain_train_test_shared_ids": 0,
            "test_rows_also_in_normalized_hatexplain_train": sum(
                s in normalized_train for s in normalized_test
            ),
            "published_dyna_train_rounds_1_to_3_rows": len(dynarows),
            "matching_normalized_test_rows": sum(s in normalized_dyna for s in normalized_test),
            "limits": "NFKC casefolded word-token equality. R4 target used historic R0 source datasets plus training rounds 1-3. Overlap with R0 and RoBERTa pretraining or paraphrases remains unknown.",
        },
        "scope": "English written posts directly scored. This benchmark gives no audio recognition, OCR or video-level hate accuracy.",
        "sources": [
            "https://github.com/hate-alert/HateXplain",
            "https://huggingface.co/facebook/roberta-hate-speech-dynabench-r4-target",
            "https://arxiv.org/abs/2012.15761",
            "https://github.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/hatexplain")
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--output", type=Path, default=ROOT / "models/hatexplain.metrics.json")
    args = parser.parse_args()
    report = evaluate(args.data, args.assets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("n_test", "precision", "recall", "f1", "accuracy", "overlap_audit")
            },
            indent=2,
        )
    )
