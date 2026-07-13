"""Download & extract the Kaggle 'Chest X-Ray Images (Pneumonia)' dataset.

Requires the Kaggle CLI and API credentials (~/.kaggle/kaggle.json). If you are
on Colab, running this in a notebook cell is usually easier:

    !pip install kaggle
    !kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data --unzip

Usage:
    python scripts/download_data.py --dest data
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DATASET = "paultimothymooney/chest-xray-pneumonia"


def _kaggle_command() -> list[str]:
    """Locate the kaggle CLI, preferring one next to the running interpreter.

    When installed in a virtualenv, ``kaggle`` may not be on the system PATH,
    so fall back to the executable sitting alongside ``sys.executable``.
    """
    on_path = shutil.which("kaggle")
    if on_path:
        return [on_path]
    sibling = Path(sys.executable).with_name("kaggle")
    if sibling.exists():
        return [str(sibling)]
    # Last resort: run it as a module (works if the package is importable).
    return [sys.executable, "-m", "kaggle"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default="data", help="Destination directory")
    args = parser.parse_args()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    print(f"Downloading '{DATASET}' into {dest} via the Kaggle CLI...")
    cmd = _kaggle_command() + ["datasets", "download", "-d", DATASET, "-p", str(dest), "--unzip"]
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        sys.exit(
            "The `kaggle` CLI was not found. Install it with `pip install kaggle` and set up "
            "~/.kaggle/kaggle.json (see https://www.kaggle.com/docs/api)."
        )
    except subprocess.CalledProcessError as exc:
        sys.exit(f"Kaggle download failed ({exc}). Check your credentials and connection.")

    # The archive extracts to <dest>/chest_xray/{train,val,test}. Some mirrors
    # nest it as chest_xray/chest_xray — flag that for the user.
    inner = dest / "chest_xray" / "chest_xray"
    if inner.exists():
        print(
            f"Note: dataset extracted with a nested folder at {inner}. "
            f"Point configs `data.root` at that path, or move it up one level."
        )
    print("Done. Next: `python scripts/prepare_splits.py --config configs/default.yaml`")


if __name__ == "__main__":
    main()
