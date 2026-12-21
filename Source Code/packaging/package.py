"""Build and refresh the single Windows executable. See Launcher.cs for first-use extraction."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile


BASE = Path(os.environ.get("SCREENING_BUILD_DIR", Path(__file__).resolve().parent)).resolve()
ROOT = BASE / "files"
BASE_EXE = BASE / "runtime-payload.bin"
FINAL = BASE / "Video Screening.exe"
TOOLS = ("app", "evaluate_uploads")


def release_files(project):
    """Source closure for the UI, local benchmarking and their imports."""
    files = {}
    todo = list(TOOLS)
    while todo:
        name = todo.pop()
        relative = f"app/{name}.py"
        path = project / f"{name}.py"
        if relative in files or not path.is_file():
            continue
        files[relative] = path
        for expr in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(expr, ast.Import):
                todo.extend(alias.name.split(".")[0] for alias in expr.names)
            elif isinstance(expr, ast.ImportFrom) and expr.module:
                todo.append(expr.module.split(".")[0])
    # Legacy and current classifiers are selectable from Model settings.
    models = project / "models"
    for name in (
        "clip.npz",
        "screening.npz",
        "pilot.npz",
        "clip.metrics.json",
        "screening.metrics.json",
        "pilot.metrics.json",
        "audience.metrics.json",
        "fusion-speech.npz",
        "fusion-all.npz",
        "video-head.npz",
        "video-fusion-all.npz",
        "video-fusion-speech.npz",
        "text-operating-point.json",
        "whole-clip-rule.json",
        "violence-cue.npz",
        "violence-cutoff.json",
        "video-head.metrics.json",
        "video-head.external.json",
        "review-policy.metrics.json",
        "violence-final.json",
        "external-review-queue.json",
    ):
        p = models / name
        if p.is_file():
            files["app/models/" + name] = p
    # Aggregate evidence views frequently acquire new reports. Include only these
    # published summary names; never bundle prediction logs or raw study media.
    for source in (project / "ui_evidence.py",):
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8-sig"))):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value.endswith(".json")
            ):
                name = node.value
                if Path(name).name == name and (models / name).is_file():
                    files["app/models/" + name] = models / name
    required = (
        "clip.npz",
        "video-head.npz",
        "video-fusion-all.npz",
        "video-fusion-speech.npz",
        "audience.metrics.json",
        "whole-clip-rule.json",
        "violence-cue.npz",
        "violence-cutoff.json",
        "text-operating-point.json",
    )
    missing = [f for f in required if "app/models/" + f not in files]
    if missing:
        raise ValueError("Missing default screening assets: " + ", ".join(missing))
    return files


def static_files(project):
    files = {}
    for root, dirs, names in os.walk(ROOT / "runtime"):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in names:
            p = Path(root) / name
            if p.suffix.lower() not in {".pyc", ".pdb", ".lib"}:
                files[p.relative_to(ROOT).as_posix()] = p
    for p in (project / "models").glob("encoder-*"):
        if p.is_file():
            files["app/models/" + p.name] = p
    for p in (project / "weights/text").rglob("*"):
        if p.is_file() and ".cache" not in p.parts:
            files["app/" + p.relative_to(project).as_posix()] = p
    manifest = project / "data/manifest.csv"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    fingerprints = project / f"data/external-rlvs/reference-fp-v1-{digest}.json"
    if not fingerprints.is_file():
        raise ValueError("Missing reference fingerprint index.")
    for p in (manifest, fingerprints):
        files["app/" + p.relative_to(project).as_posix()] = p
    return files


def append(path, files):
    index = {}
    with zipfile.ZipFile(
        path, "a", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
    ) as bundle:
        for name, p in sorted(files.items()):
            meta = zipfile.ZipInfo(name, (2026, 11, 28, 0, 0, 0))
            meta.compress_type = zipfile.ZIP_DEFLATED
            meta.compress_level = 1
            meta.file_size = p.stat().st_size
            digest = hashlib.sha256()
            with p.open("rb") as stream, bundle.open(meta, "w") as out:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
                    out.write(block)
            index[name] = digest.hexdigest()
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("base", "release"))
    parser.add_argument("--project", type=Path, required=True)
    opt = parser.parse_args()
    project = opt.project.resolve()
    if opt.task == "base":
        files = static_files(project)
        print(
            "Packaging",
            len(files),
            "static files,",
            sum(p.stat().st_size for p in files.values()),
            "bytes",
            flush=True,
        )
        tmp = BASE / "runtime-payload.partial"
        shutil.copyfile(BASE / "ScreeningStub.exe", tmp)
        index = append(tmp, files)
        tmp.replace(BASE_EXE)
        (BASE / "static-index.json").write_text(json.dumps(index, sort_keys=True), encoding="utf-8")
        print("Prepared static bundle", BASE_EXE.stat().st_size, flush=True)
    else:
        index = json.loads((BASE / "static-index.json").read_text(encoding="utf-8"))
        for name, digest in index.items():
            if name.startswith("app/"):
                current = project / name.removeprefix("app/")
                with current.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                        raise ValueError(f"Static asset changed: {name}. Run a full build.")
        tmp = BASE / "Video Screening.partial"
        shutil.copyfile(BASE_EXE, tmp)
        files = release_files(project)
        if set(index) & set(files):
            raise ValueError("Static and release entries overlap.")
        index.update(append(tmp, files))
        text = "".join(f"{digest}  {name}\n" for name, digest in sorted(index.items())).encode()
        release_id = hashlib.sha256(text).hexdigest()
        with zipfile.ZipFile(tmp, "a", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            z.writestr("bundle.sha256", text)
            z.comment = ("VideoScreening/1 " + release_id).encode("ascii")
        tmp.replace(FINAL)
        with FINAL.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        meta = {
            "release_id": release_id,
            "sha256": digest,
            "exe_size": FINAL.stat().st_size,
            "extracted_bytes": sum(p.file_size for p in zip_entries(FINAL)),
            "entries": len(index),
            "runtime": "CPython 3.13.5 build 20250612, PyTorch 2.8.0+cpu and torchvision 0.23.0+cpu",
            "app_files": sorted(files),
        }
        (BASE / "package-summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in meta.items() if k != "app_files"}), flush=True)


def zip_entries(path):
    with zipfile.ZipFile(path) as z:
        return z.infolist()


if __name__ == "__main__":
    main()
