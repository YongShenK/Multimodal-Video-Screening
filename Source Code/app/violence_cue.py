"""A frozen CLIP image/text comparison for visible interpersonal physical violence."""
import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from model import PROJECT, sha256

# Defined before running the fresh confirmation sample. No RLVS clips fit these vectors.
PROMPTS = {
    "physical_fight": [
        "a video frame of people physically fighting",
        "a scene where one person is physically attacking another",
        "a recording of a violent physical confrontation between people",
        "a photo of a person being struck during a fight",
    ],
    "ordinary_activity": [
        "a video frame of people carrying out everyday activities peacefully",
        "a scene of people talking or standing together",
        "a recording of people playing a sport or exercising",
        "a photo of a crowded public place with ordinary activity",
    ],
}
WEIGHT = "bd41409c7f2bb021cd96142f3a490caa78494cf4ec7f245d916bc33641a80d09"


def build(checkpoint, output):
    import open_clip
    import torch
    from PIL import Image
    from model import FrameEncoder
    from train import atomic_npz

    if sha256(checkpoint) != WEIGHT:
        raise ValueError("Expected the pinned OpenAI ViT-B/32 image/text checkpoint.")
    torch.set_num_threads(3)
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained=None)
    open_clip.load_checkpoint(model, str(checkpoint), strict=True)
    model.eval()
    vectors = []
    with torch.inference_mode():
        for phrases in PROMPTS.values():
            embeddings = model.encode_text(open_clip.tokenize(phrases), normalize=True)
            vectors.append(torch.nn.functional.normalize(embeddings.mean(0), dim=0).numpy())
        pixels = np.random.default_rng(1976).integers(0, 256, size=(300, 214, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        official = model.encode_image(preprocess(image)[None], normalize=True).numpy()[0]
        deployed = FrameEncoder("clip", checkpoint, "cpu").encode([image])[0]
        agreement = float(official @ deployed)
    if agreement < .999:
        raise ValueError(f"The two CLIP image projections disagree (cosine {agreement:.5f}).")
    atomic_npz(output, anchors=np.stack(vectors), weights_sha256=WEIGHT,
               protocol=json.dumps(PROMPTS), projection_agreement=agreement)
    print(f"Saved {output}. Official/deployed visual embedding cosine {agreement:.6f}.")


@lru_cache(maxsize=2)
def load_anchors(path, modified_ns, weights_hash):
    with np.load(path,allow_pickle=False) as saved:
        if str(saved["weights_sha256"]) != weights_hash:
            raise ValueError("The violence cue uses a different image encoder.")
        return saved["anchors"]


def score_cue(embeddings, timestamps, anchors):
    margins = embeddings @ (anchors[0]-anchors[1])
    n = max(1, math.ceil(len(margins)/4))
    margin = float(np.sort(margins)[-n:].mean())
    return {"flagged":margin>0., "similarity_margin":margin,
            "peak_seconds":float(timestamps[int(np.argmax(margins))]), "samples":len(margins)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,default=PROJECT/"weights/clip-vit-b32.bin")
    p.add_argument("--output",type=Path,default=PROJECT/"models/violence-cue.npz")
    args=p.parse_args()
    build(args.weights,args.output)
