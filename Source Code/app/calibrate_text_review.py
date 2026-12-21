"""Select a hate-review operating point on HateXplain validation and compare on official test."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from evaluate_hatexplain import norm
from model import PROJECT, sha256
from prepare_text import DATA_REV, HATE_REV
from text_branch import score_texts


def measures(actual, scores, threshold):
    pred = scores >= threshold
    tp = int((actual & pred).sum())
    fp = int((~actual & pred).sum())
    fn = int((actual & ~pred).sum())
    tn = int((~actual & ~pred).sum())
    return dict(n=len(scores), tp=tp, fp=fp, fn=fn, tn=tn, precision=tp/max(1,tp+fp),
                recall=tp/max(1,tp+fn), f1=2*tp/max(1,2*tp+fp+fn), accuracy=(tp+tn)/len(scores))


def examples(posts, ids):
    texts,labels=[],[]
    for post_id in ids:
        post=posts[post_id]
        votes=Counter(r["label"] for r in post["annotators"])
        label,count=votes.most_common(1)[0]
        if count<=sum(votes.values())/2 or label not in {"hatespeech","normal","offensive"}:
            raise ValueError("Reference labels require a three-way majority.")
        texts.append(" ".join(post["post_tokens"]))
        labels.append(label=="hatespeech")
    return texts,np.array(labels,dtype=bool)


def run(data, assets, output):
    posts=json.loads((data/"dataset.json").read_text(encoding="utf-8"))
    splits=json.loads((data/"post_id_divisions.json").read_text(encoding="utf-8"))
    if set(splits["val"]) & set(splits["test"]):
        raise ValueError("Validation and test IDs overlap.")
    val_text,val_y=examples(posts,splits["val"])
    val_scores=np.asarray(score_texts(val_text,assets)[0])
    thresholds=np.unique(np.r_[.5,val_scores[val_scores>=.5]])
    options=[(float(t),measures(val_y,val_scores,t)) for t in thresholds]
    eligible=[r for r in options if r[1]["recall"]>=.8]
    if not eligible:
        raise ValueError("The validation recall target is unattainable at these cutoffs.")
    threshold,validation=max(eligible,key=lambda r:(r[1]["f1"],r[1]["recall"],-r[0]))
    test_text,y=examples(posts,splits["test"])
    scores=np.asarray(score_texts(test_text,assets)[0])
    known=set(map(norm,val_text))
    fresh=np.array([norm(text) not in known for text in test_text])
    result=dict(threshold=threshold, model_revision=HATE_REV, dataset_revision=DATA_REV,
                weights_sha256=sha256(assets/"hate/model.safetensors"),
                dataset_sha256=sha256(data/"dataset.json"), baseline_threshold=.5,
                method="Maximise validation hate F1 among cutoffs >=0.5 with at least 80% validation hate recall. Prefer higher recall on ties. Pretrained classifier weights stay fixed.",
                validation=validation, original_validation=measures(val_y,val_scores,.5),
                test=measures(y,scores,threshold), original_test=measures(y,scores,.5),
                test_excluding_validation_text_matches=measures(y[fresh],scores[fresh],threshold),
                limits="Previously reported official test split; reference labels apply to English written posts. End-to-end video hate accuracy requires separate annotations.")
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=PROJECT/"data/hatexplain")
    p.add_argument("--assets",type=Path,default=PROJECT/"weights/text")
    p.add_argument("--output",type=Path,default=PROJECT/"models/text-operating-point.json")
    a=p.parse_args()
    run(a.data,a.assets,a.output)
