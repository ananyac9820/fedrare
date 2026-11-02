"""
Build the shareable zips.

    python scripts/make_release_zip.py

Writes two files into dist/ (gitignored):

  fedrare-project.zip     every tracked file, under a fedrare/ folder. ~5 MB. This is the
                          one to share. It is `git archive` of HEAD, so it contains exactly
                          what is committed - no node_modules, no virtualenv, no scratch
                          files, and nothing uncommitted.

  fedrare-data-pack.zip   the extracted image features, ~89 MB. Optional. Without it the
                          website, the demo and the console all still run; the console's
                          accuracy numbers show as a dash and the seeder will not run,
                          because both need these files. The alternative is to rebuild them
                          with scripts/05_extract_features.py (144 MB download, ~35 min).

The data pack is kept separate on purpose: 5 MB goes anywhere, 89 MB does not.
"""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
PREFIX = "fedrare/"

FEATURES = [
    "fed_isic2019_densenet121_train.npz",
    "fed_isic2019_densenet121_test.npz",
    "fed_isic2019_densenet121.json",
]

DATA_PACK_README = """EARN - data pack
================

The extracted image features for Fed-ISIC2019. Unzip the three files into the project's
data/features/ folder, so you end up with:

    fedrare/data/features/fed_isic2019_densenet121_train.npz
    fedrare/data/features/fed_isic2019_densenet121_test.npz
    fedrare/data/features/fed_isic2019_densenet121.json

What they are: every one of the 23,247 dermoscopy images, passed once through a frozen
DenseNet-121 and saved as 1,024 numbers each, split into the study's train and test sets.
The images themselves are not here and are not needed - the whole project trains on these
numbers.

What they unlock: the console's accuracy figures, `python -m server.seed_demo`, and every
script in scripts/ from 06 onwards.

You can rebuild them yourself instead with `python scripts/05_extract_features.py`, which
downloads the dataset (144 MB) and takes about 35 minutes on a laptop CPU. The output is
identical - the extractor is deterministic and the model is frozen.

Dataset: Hugging Face mirror flwrlabs/fed-isic2019, FLamby-derived, CC BY-NC 4.0. Cite
FLamby and the source datasets (HAM10000, BCN20000, MSK) in any publication.
"""


def check_clean() -> None:
    """Warn if work is uncommitted: `git archive` ships HEAD, not the working tree."""
    out = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    dirty = [l for l in out.splitlines() if not l.startswith("??")]
    if dirty:
        print("  ! uncommitted changes - these will NOT be in the zip:")
        for line in dirty:
            print(f"      {line}")


def build_source() -> Path:
    out = DIST / "fedrare-project.zip"
    subprocess.run(["git", "archive", "--format=zip", "-9", f"--prefix={PREFIX}",
                    "-o", str(out), "HEAD"], cwd=ROOT, check=True)
    return out


def build_data_pack() -> Path | None:
    src = ROOT / "data" / "features"
    missing = [f for f in FEATURES if not (src / f).exists()]
    if missing:
        print(f"  ! skipping the data pack, missing: {', '.join(missing)}")
        print("    build them with: python scripts/05_extract_features.py")
        return None
    out = DIST / "fedrare-data-pack.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("README.txt", DATA_PACK_README)
        for f in FEATURES:
            z.write(src / f, f)
    return out


def main() -> int:
    DIST.mkdir(exist_ok=True)
    check_clean()
    made = [build_source(), build_data_pack()]
    print()
    for path in made:
        if path is None:
            continue
        with zipfile.ZipFile(path) as z:
            n = len(z.namelist())
        print(f"  {path.relative_to(ROOT)}  {path.stat().st_size / 1e6:.1f} MB  ({n} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
