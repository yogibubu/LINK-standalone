"""Verify and install a portable LINK working-source distribution."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
import shutil


def verify(root):
    root = root.resolve()
    record = json.loads((root / "source-manifest.json").read_text())
    if record.get("schema") != "matrix.link.standalone.source.v1":
        raise ValueError("Unsupported source manifest")
    expected_files = set(record["files"])
    for name, expected in record["files"].items():
        relative = PurePosixPath(name)
        path = root / name
        if relative.is_absolute() or ".." in relative.parts or path.is_symlink():
            raise ValueError(f"Unsafe manifest path: {name}")
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Escaping manifest path: {name}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Source checksum mismatch: {name}")
    # Reject additions to code/build inputs as well as modifications/deletions.
    for directory in (root / "source", root / "src"):
        for path in directory.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"Unlisted symlink: {path}")
            if path.is_file() and "__pycache__" not in path.parts:
                if str(path.relative_to(root)) not in expected_files:
                    raise ValueError(f"Unlisted source file: {path}")
    for name in record["components"]:
        if not name.startswith("matrix-") or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in name):
            raise ValueError("Unsafe component name")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Lightweight checks; no imports/builds")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    record = verify(root)
    if args.verify_only:
        print(f"Verified {len(record['files'])} files; no scientific qualification claimed")
        return
    # pip/setuptools can modify their source inputs: build disposable copies.
    with tempfile.TemporaryDirectory(prefix="link-install-") as temporary:
        stage = Path(temporary)
        projects = []
        for name in record["components"]:
            target = stage / name
            shutil.copytree(root / "source/packages" / name, target)
            extras = record["selected_extras"][name]
            projects.append(str(target) + ("[" + ",".join(extras) + "]" if extras else ""))
        wrapper = stage / "profile"
        wrapper.mkdir()
        for name in ("pyproject.toml", "LICENSE"):
            shutil.copy2(root / name, wrapper / name)
        shutil.copytree(root / "src", wrapper / "src")
        projects.append(str(wrapper) + "[qualification]")
        subprocess.run([sys.executable, "-m", "pip", "install", *projects], check=True)
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)


if __name__ == "__main__":
    main()
