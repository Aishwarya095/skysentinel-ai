"""Build a clean SkySentinel source ZIP and validate its manifest."""
from pathlib import Path
import argparse
import os
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
INCLUDE = (
    "app.py", ".gitignore", ".streamlit", "config", "docs", "skysentinel",
    "scripts", "tests", "ui", "README.md", "requirements.txt", "packages.txt",
    "LICENSE", "yolov8n.pt",
)
REQUIRED = {"app.py", "requirements.txt", "yolov8n.pt", "skysentinel/storage/schema.sql"}
EXCLUDED_PARTS = {".venv", "venv", "__pycache__", ".pytest_cache", ".git", "data", "node_modules"}


def files_to_package():
    for name in INCLUDE:
        path = ROOT / name
        if not path.exists():
            continue
        candidates = [path] if path.is_file() else path.rglob("*")
        for item in candidates:
            if not item.is_file():
                continue
            rel = item.relative_to(ROOT)
            if any(part in EXCLUDED_PARTS for part in rel.parts):
                continue
            if item.name == "secrets.toml" or item.name.startswith(".env"):
                continue
            yield item, rel.as_posix()


def build(output: Path) -> tuple[int, int]:
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix="skysentinel-release-", suffix=".zip", dir=output.parent)
    os.close(fd)
    temp = Path(temp_name)
    try:
        entries = list(files_to_package())
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for path, rel in entries:
                archive.write(path, rel)
        with zipfile.ZipFile(temp) as archive:
            names = set(archive.namelist())
            missing = REQUIRED - names
            forbidden = [n for n in names if any(p in EXCLUDED_PARTS for p in Path(n).parts)
                         or Path(n).name == "secrets.toml" or Path(n).name.startswith(".env")]
            if missing or forbidden:
                raise RuntimeError(f"Archive check failed: missing={sorted(missing)}, forbidden={forbidden[:5]}")
            corrupt_member = archive.testzip()
            if corrupt_member:
                raise RuntimeError(f"Corrupt ZIP member: {corrupt_member}")
        os.replace(temp, output)
        return len(entries), output.stat().st_size
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "SkySentinel_AI_release.zip")
    args = parser.parse_args()
    count, size = build(args.output)
    print(f"Created {args.output.resolve()} ({count} files, {size} bytes); archive checks passed.")


if __name__ == "__main__":
    main()
