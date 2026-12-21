"""Build the single-file offline desktop app with a Windows CPython 3.13 interpreter."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

from prepare import DOWNLOADS_SHA256


SOURCE = Path(__file__).resolve().parent
URLS = {
    "standalone-python.tar.gz": "https://github.com/astral-sh/python-build-standalone/releases/download/20250612/cpython-3.13.5%2B20250612-x86_64-pc-windows-msvc-install_only.tar.gz",
    "torch-2.8.0+cpu-cp313-cp313-win_amd64.whl": "https://download-r2.pytorch.org/whl/cpu/torch-2.8.0%2Bcpu-cp313-cp313-win_amd64.whl",
    "torchvision-0.23.0+cpu-cp313-cp313-win_amd64.whl": "https://download-r2.pytorch.org/whl/cpu/torchvision-0.23.0%2Bcpu-cp313-cp313-win_amd64.whl",
}


def get(path, url, expected):
    def digest(p):
        with p.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    if path.is_file() and digest(path) == expected:
        return
    part = path.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=90) as response, part.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)
    if digest(part) != expected:
        raise RuntimeError(f"Unexpected digest for {path.name}")
    part.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--project",
        type=Path,
        default=SOURCE.parent,
        help="folder with app.py, models, weights, data",
    )
    p.add_argument(
        "--environment", type=Path, help="complete CPython 3.13 x64 inference environment"
    )
    p.add_argument(
        "--work",
        type=Path,
        required=True,
        help="new or previously compatible packaging work folder",
    )
    p.add_argument(
        "--release-only",
        action="store_true",
        help="reuse the verified runtime payload for source or small trained-head/report changes",
    )
    opt = p.parse_args()
    if sys.platform != "win32" or sys.version_info[:2] != (3, 13) or sys.maxsize <= 2**32:
        p.error("Run with 64-bit Windows CPython 3.13.")
    project = opt.project.resolve()
    environment = opt.environment
    if environment is None:
        opts = (project.parent / ".runtime", project / ".runtime", project.parent / "runtime")
        environment = next(
            (folder for folder in opts if (folder / "Lib/site-packages/rapidocr").is_dir()), None
        )
    if environment is None or not (project / "app.py").is_file():
        p.error("Specify the project and inference environment.")
    work = opt.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "SCREENING_BUILD_DIR": str(work)}

    def run(*args):
        subprocess.run([str(a) for a in args], cwd=work, env=env, check=True)

    if not opt.release_only:
        downloads = work / "downloads"
        downloads.mkdir(exist_ok=True)
        for name, sha in DOWNLOADS_SHA256.items():
            get(downloads / name, URLS[name], sha)
        csc = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        run(
            csc,
            "/nologo",
            "/optimize+",
            "/platform:x64",
            "/target:winexe",
            "/reference:System.IO.Compression.dll",
            "/reference:System.Drawing.dll",
            "/reference:System.Windows.Forms.dll",
            "/out:ScreeningStub.exe",
            SOURCE / "Launcher.cs",
        )
        run(sys.executable, SOURCE / "prepare.py", project, "--environment", environment.resolve())
        run(sys.executable, SOURCE / "package.py", "base", "--project", project)
    run(sys.executable, SOURCE / "package.py", "release", "--project", project)
    print("Created", work / "Video Screening.exe", flush=True)


if __name__ == "__main__":
    main()
