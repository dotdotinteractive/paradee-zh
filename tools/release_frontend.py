#!/usr/bin/env python3
"""Re-stage the paradee_zh wheel consumed by the browser demo (and desktop).

The demo page (demo/index.html) and the desktop Pyodide worker both load the
G2P frontend from the paradee_zh wheel in their bundled wheel sets — there is
no JS mirror of polyphone_overrides.py anymore. After editing
paradee_zh/polyphone_overrides.py (or anything else in the frontend), run
this from the repo root:

    python tools/release_frontend.py             # bump patch, build, stage demo
    python tools/release_frontend.py --no-bump   # same version, for iteration

Steps:
  1. Gate: run the pytest suite; refuse to ship a red tree.
  2. Bump the patch version in pyproject.toml and paradee_zh/__init__.py.
  3. Build the wheel with `uv build --wheel`.
  4. Strip `Requires-Dist:` / `Requires-Python:` from the wheel METADATA (and
     fix the RECORD entry) so Pyodide consumers never resolve
     numpy/onnxruntime from PyPI — each consumer bundles its own dependency
     closure (demo: micropip over demo/pyodide-packages/; desktop worker:
     py.loadPackage over its vendored pyodide-packages/). The worker also
     runs CPython 3.13, which the project's `<3.13` bound would reject.
  5. Copy the wheel into demo/pyodide-packages/ (replacing the previous
     paradee_zh-*.whl) and refresh the WHEELS entry in demo/index.html.
  6. Print the sha256 and the desktop vendor command.

The desktop copy is vendored separately (it lives in the IELTS_VOC repo):
run its tools/vendor-paradee-zh.mjs afterwards, pointing at the wheel this
script printed.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO_PKG_DIR = ROOT / "demo" / "pyodide-packages"
DEMO_INDEX = ROOT / "demo" / "index.html"
WHEEL_TOKEN_RE = re.compile(r"paradee_zh-\d+(?:\.\d+)*-py3-none-any\.whl")


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd))
    return subprocess.run(cmd, check=True, text=True, **kw)


def gate() -> None:
    print("== gate: pytest ==")
    run([sys.executable, "-m", "pytest", str(ROOT / "tests"), "-q"], cwd=ROOT)


def bump_patch() -> str:
    pyproject = ROOT / "pyproject.toml"
    init = ROOT / "paradee_zh" / "__init__.py"
    text = pyproject.read_text(encoding="utf-8")
    m = re.search(r'^version = "(\d+)\.(\d+)\.(\d+)"', text, re.M)
    if not m:
        sys.exit("could not find version in pyproject.toml")
    major, minor, patch = (int(g) for g in m.groups())
    old_ver = f"{major}.{minor}.{patch}"
    new = f"{major}.{minor}.{patch + 1}"
    pyproject.write_text(
        text.replace(f'version = "{old_ver}"', f'version = "{new}"', 1),
        encoding="utf-8",
    )
    init_text = init.read_text(encoding="utf-8")
    if init_text.count(f'__version__ = "{old_ver}"') != 1:
        sys.exit("could not find __version__ in paradee_zh/__init__.py")
    init.write_text(init_text.replace(f'__version__ = "{old_ver}"', f'__version__ = "{new}"', 1), encoding="utf-8")
    print(f"bumped {old_ver} -> {new}")
    return new


def current_version() -> str:
    init = (ROOT / "paradee_zh" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'__version__ = "([^"]+)"', init)
    if not m:
        sys.exit("could not read __version__")
    return m.group(1)


def find_uv() -> str:
    uv = shutil.which("uv")
    if uv:
        return uv
    fallback = Path.home() / ".local" / "bin" / "uv"
    if fallback.is_file():
        return str(fallback)
    sys.exit("uv not found (PATH or ~/.local/bin/uv)")


def build_wheel(version: str) -> Path:
    print("== build wheel ==")
    run([find_uv(), "build", "--wheel"], cwd=ROOT)
    expected = ROOT / "dist" / f"paradee_zh-{version}-py3-none-any.whl"
    if not expected.is_file():
        candidates = sorted((ROOT / "dist").glob(f"paradee_zh-{version}-*.whl"))
        if not candidates:
            sys.exit(f"build did not produce {expected.name}")
        expected = candidates[0]
    return expected


def strip_metadata(wheel: Path) -> None:
    """Remove Requires-Dist/Requires-Python so consumers resolve nothing."""
    print("== strip consumer-hostile metadata ==")
    with zipfile.ZipFile(wheel) as zf:
        entries = [(info, zf.read(info.filename)) for info in zf.infolist()]
    metadata_name = next(
        info.filename for info, _ in entries if info.filename.endswith(".dist-info/METADATA")
    )
    record_name = metadata_name.rsplit("/", 1)[0] + "/RECORD"

    # Pass 1: compute the stripped METADATA.
    stripped = 0
    kept_lines = []
    for info, data in entries:
        if info.filename == metadata_name:
            for line in data.decode("utf-8").split("\n"):
                if line.startswith(("Requires-Dist:", "Requires-Python:")):
                    stripped += 1
                    continue
                kept_lines.append(line)
    if not kept_lines:
        sys.exit("METADATA not found in wheel")
    new_meta = "\n".join(kept_lines).encode("utf-8")

    # Pass 2: rebuild the zip, fixing the RECORD hash for METADATA.
    new_entries = []
    for info, data in entries:
        if info.filename == metadata_name:
            data = new_meta
        elif info.filename == record_name:
            digest = base64.urlsafe_b64encode(hashlib.sha256(new_meta).digest()).decode()
            kept = []
            for line in data.decode("utf-8").split("\n"):
                if line.startswith(metadata_name + ","):
                    line = f"{metadata_name},sha256={digest.rstrip('=')},{len(new_meta)}"
                kept.append(line)
            data = "\n".join(kept).encode("utf-8")
        new_entries.append((info, data))
    tmp = wheel.with_suffix(".whl.tmp")
    with zipfile.ZipFile(tmp, "w") as zf:
        for info, data in new_entries:
            zi = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            zi.compress_type = info.compress_type
            zi.external_attr = info.external_attr
            zf.writestr(zi, data)
    tmp.replace(wheel)
    if not stripped:
        print("note: nothing to strip (metadata already clean)")
    else:
        print(f"stripped {stripped} metadata line(s); RECORD updated")


def stage_demo(wheel: Path) -> None:
    print("== stage demo ==")
    DEMO_PKG_DIR.mkdir(parents=True, exist_ok=True)
    for old in DEMO_PKG_DIR.glob("paradee_zh-*.whl"):
        old.unlink()
        print("removed old", old.name)
    dest = DEMO_PKG_DIR / wheel.name
    shutil.copyfile(wheel, dest)
    print("copied", dest)

    html = DEMO_INDEX.read_text(encoding="utf-8")
    if WHEEL_TOKEN_RE.search(html):
        html = WHEEL_TOKEN_RE.sub(wheel.name, html)
        print("WHEELS entry refreshed")
    else:
        m = re.search(r"const WHEELS = \[", html)
        if not m:
            sys.exit("could not find WHEELS array in demo/index.html")
        end = html.index("\n];", m.end())
        html = html[: end + 1] + f'  "{wheel.name}",\n' + html[end + 1 :]
        print("WHEELS entry inserted")
    DEMO_INDEX.write_text(html, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-bump", action="store_true", help="build the current version without bumping")
    args = ap.parse_args()

    gate()
    version = current_version() if args.no_bump else bump_patch()
    if not args.no_bump:
        # keep pyproject and __init__ in lockstep
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        if f'version = "{version}"' not in pyproject:
            sys.exit("pyproject version mismatch after bump")
    wheel = build_wheel(version)
    strip_metadata(wheel)
    stage_demo(wheel)

    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    print()
    print(f"wheel:  {wheel}")
    print(f"sha256: {digest}")
    print(f"size:   {wheel.stat().st_size} bytes")
    print()
    print("next:")
    print("  1. demo e2e (headless): serve demo/ and check a synthesis run")
    print("  2. desktop: node <IELTS_VOC>/desktop-dict/tools/vendor-paradee-zh.mjs \\")
    print(f"              {DEMO_PKG_DIR / wheel.name}")
    print("  3. commit both repos (paradee-zh: version bump + demo; IELTS_VOC: resources)")


if __name__ == "__main__":
    main()