"""Assemble the portable Windows runtime from the pinned Python/CPU binaries and release environment."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
import zipfile

BASE = Path(os.environ.get("SCREENING_BUILD_DIR", Path(__file__).resolve().parent)).resolve()
RUNTIME = BASE / "files/runtime"
DOWNLOADS = BASE / "downloads"
DOWNLOADS_SHA256 = {
    "standalone-python.tar.gz": "8f4d4c7d270406be1f8f93b9fd2fd13951e4da274ba59d170f411a20cb1725b3",
    "torch-2.8.0+cpu-cp313-cp313-win_amd64.whl": "e1ee1b2346ade3ea90306dfbec7e8ff17bc220d344109d189ae09078333b0856",
    "torchvision-0.23.0+cpu-cp313-cp313-win_amd64.whl": "82928788025170c62e7df1120dcdc0cd175bfc31c08374613ce6d1a040bc0cda",
}


def keep(relative):
    p = PurePosixPath(relative)
    if any(part in {"__pycache__", ".git", "tests", "test"} for part in p.parts):
        return False
    return (
        p.suffix.lower() not in {".pdb", ".pyc", ".pyo", ".lib", ".exp", ".ilk"}
        and p.name != "direct_url.json"
    )


def copy_file(pair):
    src, dest = pair
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or src.stat().st_size != dest.stat().st_size:
        shutil.copyfile(src, dest)


def tree(src, dest):
    for root, dirs, files in os.walk(src):
        relative = Path(root).relative_to(src)
        dirs[:] = [d for d in dirs if keep(relative / d)]
        for name in files:
            p = relative / name
            if keep(p):
                yield src / p, dest / p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--environment", type=Path)
    args = parser.parse_args()
    project = args.project.resolve()
    environment = (args.environment or project / ".runtime").resolve()
    lib = environment / "Lib/site-packages"
    if not (lib / "rapidocr").is_dir():
        raise ValueError("Choose the complete Windows inference environment.")
    pkg_sha = {}
    for filename, expected in DOWNLOADS_SHA256.items():
        p = DOWNLOADS / filename
        with p.open("rb") as f:
            pkg_sha[p.name] = hashlib.file_digest(f, "sha256").hexdigest()
        if pkg_sha[p.name] != expected:
            raise ValueError(f"Download SHA-256 mismatch: {filename}")
    print("Pinned download digests", pkg_sha, flush=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with tarfile.open(DOWNLOADS / "standalone-python.tar.gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            rel = PurePosixPath(member.name).relative_to("python")
            if (
                not keep(rel)
                or ".." in rel.parts
                or rel.parts[0].lower() in {"include", "scripts", "libs"}
            ):
                continue
            if rel.parts[:2] in {("Lib", "ensurepip"), ("Lib", "site-packages")}:
                continue
            dest = RUNTIME / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)
    print("Standalone CPython ready", flush=True)
    site = RUNTIME / "Lib/site-packages"
    files = []
    replacing = {"torch", "torchvision", "functorch", "torchgen", "pip"}
    for p in lib.iterdir():
        if (
            p.name in replacing
            or p.name.startswith(("torch-", "torchvision-", "pip-", "~"))
            or not keep(p.name)
        ):
            continue
        if p.is_dir():
            files.extend(tree(p, site / p.name))
        else:
            files.append((p, site / p.name))
    files.extend(tree(environment / "share/ffpyplayer", RUNTIME / "share/ffpyplayer"))
    # Microsoft C++ runtime beside the portable interpreter, including the DLLs required by wheel extensions.
    redistributables = (
        "msvcp140.dll",
        "msvcp140_1.dll",
        "msvcp140_2.dll",
        "msvcp140_atomic_wait.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "vcomp140.dll",
        "concrt140.dll",
    )
    for name in redistributables:
        candidates = [
            environment / name,
            Path(sys.base_prefix) / name,
            Path(os.environ["SystemRoot"]) / "System32" / name,
        ]
        src = next((p for p in candidates if p.is_file()), None)
        if src and not (RUNTIME / name).is_file():
            files.append((src, RUNTIME / name))
    print(f"Copying {len(files):,} runtime files", flush=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(copy_file, files))
    for wheel in sorted(DOWNLOADS / n for n in DOWNLOADS_SHA256 if n.endswith(".whl")):
        with zipfile.ZipFile(wheel) as z:
            for file in z.infolist():
                rel = PurePosixPath(file.filename)
                if (
                    file.is_dir()
                    or not keep(rel)
                    or ".." in rel.parts
                    or rel.parts[:2] == ("torch", "include")
                    or ".data" in rel.parts[0]
                ):
                    continue
                dest = site / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(file) as source, dest.open("wb") as out:
                    shutil.copyfileobj(source, out)
    (BASE / "download-digests.json").write_text(json.dumps(pkg_sha, indent=2), encoding="utf-8")
    print("Portable runtime dependencies ready", flush=True)


if __name__ == "__main__":
    main()
