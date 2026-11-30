"""Build the Lambda deployment package (zip) for linux x86_64 or arm64.

    python -m paperqa.serverless.package --arch x86_64 --out build/lambda-x86_64 [--zip] [--with-boto3]

Installs only the serving runtime (no psycopg, qdrant-client, lxml, tiktoken, grobid/ingest deps;
boto3 comes with the Lambda Python runtime) as manylinux wheels via `uv pip install --target`,
pinned to the versions in the current environment, copies src/paperqa, strips caches/tests and
reports the unzipped size against Lambda's 250 MB limit.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

RUNTIME_DEPS = [
    "fastapi", "uvicorn", "pydantic", "pydantic-settings", "httpx", "numpy", "fastembed", "langgraph",
]
PLATFORMS = {"x86_64": "x86_64-manylinux_2_28", "arm64": "aarch64-manylinux_2_28"}
LIMIT_MB = 250
STRIP_DIRS = {"__pycache__", "tests", "test", "testing"}
# Optional at runtime: zstandard (httpx/langsmith import it in try/except; bundles ship as .tar.gz),
# hf_xet (only for Hugging Face downloads; models ship in the bundle), onnxruntime's offline tooling.
SLIM_REMOVE = ["zstandard", "hf_xet", "onnxruntime/transformers", "onnxruntime/quantization", "onnxruntime/tools"]
# Never shipped: ingest-only / server-only packages (the import shims cover their imports).
EXCLUDE_TOP = {"psycopg", "psycopg_binary", "qdrant_client", "grpc", "grpcio", "lxml", "tiktoken", "boto3",
               "botocore", "s3transfer", "moto"}


def _size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def _strip(root: Path) -> None:
    for d in sorted(root.rglob("*"), key=lambda p: -len(p.parts)):
        if d.is_dir() and d.name in STRIP_DIRS and "paperqa" not in d.parts:
            shutil.rmtree(d, ignore_errors=True)
    for f in root.rglob("*"):
        if f.is_file() and (f.suffix in (".pyc", ".pyo", ".pyi") or f.name in ("RECORD",)):
            f.unlink(missing_ok=True)


def _constraints() -> Path:
    out = subprocess.run(["uv", "pip", "freeze", "--python", sys.executable], check=True, capture_output=True,
                         text=True).stdout
    keep = [ln for ln in out.splitlines() if "==" in ln and not ln.lower().startswith(("paperqa", "-e"))]
    fd, name = tempfile.mkstemp(suffix=".txt")
    os.close(fd)
    f = Path(name)
    f.write_text("\n".join(keep), "utf-8")
    return f


def build(arch: str, out: Path, with_boto3: bool = False, make_zip: bool = False, slim: bool = True,
          compile_pyc: bool = True) -> dict:
    src = Path(__file__).resolve().parents[1]  # src/paperqa
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    deps = RUNTIME_DEPS + (["boto3"] if with_boto3 else [])
    cons = _constraints()
    cmd = ["uv", "pip", "install", "--target", str(out), "--python-platform", PLATFORMS[arch],
           "--python-version", "3.12", "--no-build", "--constraint", str(cons), *deps]
    subprocess.run(cmd, check=True)
    os.unlink(cons)
    for name in list(out.iterdir()):
        top = name.name.split("-")[0].lower()
        if top in EXCLUDE_TOP and not (with_boto3 and top in {"boto3", "botocore", "s3transfer"}):
            shutil.rmtree(name, ignore_errors=True) if name.is_dir() else name.unlink()
    shutil.copytree(src, out / "paperqa", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    before = _size(out)
    _strip(out)
    if slim:
        for rel in SLIM_REMOVE:
            shutil.rmtree(out / rel, ignore_errors=True)
    if compile_pyc:
        # /var/task is read-only on Lambda: without shipped .pyc every cold start recompiles every
        # module. unchecked-hash pycs are valid regardless of file mtimes. Must run on CPython 3.12.
        assert sys.version_info[:2] == (3, 12), "compile with CPython 3.12 (the Lambda runtime)"
        import compileall

        compileall.compile_dir(str(out), quiet=1, workers=0,
                               invalidation_mode=__import__("py_compile").PycInvalidationMode.UNCHECKED_HASH)
    after = _size(out)
    top = sorted(((_size(p) if p.is_dir() else p.stat().st_size, p.name) for p in out.iterdir()), reverse=True)
    res = {"arch": arch, "unzipped_mb": round(after / 1e6, 1), "before_strip_mb": round(before / 1e6, 1),
           "limit_mb": LIMIT_MB, "largest": [(n, round(s / 1e6, 1)) for s, n in top[:12]]}
    if make_zip:
        z = out.with_suffix(".zip")
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for f in sorted(out.rglob("*")):
                if f.is_file():
                    zf.write(f, f.relative_to(out).as_posix())
        res["zip_mb"] = round(z.stat().st_size / 1e6, 1)
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=sorted(PLATFORMS), default="x86_64")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--zip", action="store_true")
    ap.add_argument("--with-boto3", action="store_true", help="bundle boto3 instead of using the runtime's")
    ap.add_argument("--no-slim", action="store_true", help="keep zstandard / hf_xet / onnxruntime tooling")
    ap.add_argument("--no-compile", action="store_true", help="do not ship precompiled .pyc files")
    a = ap.parse_args(argv)
    r = build(a.arch, a.out, a.with_boto3, a.zip, slim=not a.no_slim, compile_pyc=not a.no_compile)
    print(r)
    if r["unzipped_mb"] > LIMIT_MB:
        sys.exit(f"package is {r['unzipped_mb']} MB > {LIMIT_MB} MB")


if __name__ == "__main__":
    main()
