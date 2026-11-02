"""
Fill the console with the six real hospitals' data, so the demonstration has something
to show before anyone uploads anything.

Where the data comes from
-------------------------
Fed-ISIC2019's **training** split, exactly as the study uses it, kept in its real
hospital grouping: centre 0 becomes Hospital 1, centre 1 becomes Hospital 2, and so on.
Nothing is rebalanced, resampled or invented - each hospital gets its own cases and its
own class mix, including the ones where a rare disease is almost absent.

The test split is never touched. That is what the sandbox model is scored against, so
seeding from it would make every number here a lie.

What is seeded, and what is not
-------------------------------
The features (1,024 numbers per image) are copied from
data/features/fed_isic2019_densenet121_train.npz, which the study extracted once with the
frozen DenseNet-121. The source images themselves are not on this machine, so the seeded
batches have no image files behind them - they carry a note saying where they came from,
and the console shows that note. A batch uploaded through the UI is the real thing: image
files and all.

Usage
-----
    python -m server.seed_demo                 # seed data only
    python -m server.seed_demo --rounds 5      # seed, then run 5 EARN rounds
    python -m server.seed_demo --clear         # throw the seeded data away first
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from server import federated, store

TRAIN_FEATURES = ROOT / "data" / "features" / "fed_isic2019_densenet121_train.npz"
BATCHES_PER_HOSPITAL = 3
SEED = 20261030


def load_train() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not TRAIN_FEATURES.exists():
        raise SystemExit(
            f"missing {TRAIN_FEATURES.relative_to(ROOT)} - run scripts/05_extract_features.py first")
    d = np.load(TRAIN_FEATURES)
    return d["features"], d["labels"], d["centers"]


def clear_seeded(conn) -> int:
    """Remove the seeded batches (and only those), leaving real uploads alone."""
    rows = conn.execute(
        "SELECT id, features_path FROM submissions WHERE note LIKE 'Seeded from%'").fetchall()
    for row in rows:
        conn.execute("DELETE FROM images WHERE submission_id = ?", (row["id"],))
        conn.execute("DELETE FROM submissions WHERE id = ?", (row["id"],))
        if row["features_path"]:
            path = Path(row["features_path"])
            if path.exists():
                path.unlink()
    return len(rows)


def seed(conn, features, labels, centres, n_classes: int) -> list[dict]:
    rng = np.random.default_rng(SEED)
    summary = []
    for centre in sorted(set(int(c) for c in centres)):
        hospital_id = centre + 1
        name = f"Hospital {hospital_id}"
        rows = np.flatnonzero(centres == centre)
        rng.shuffle(rows)
        parts = np.array_split(rows, BATCHES_PER_HOSPITAL)

        total = np.zeros(n_classes, dtype=int)
        for part_no, part in enumerate(parts, start=1):
            if not len(part):
                continue
            counts = np.bincount(labels[part], minlength=n_classes)
            total += counts
            note = (f"Seeded from the Fed-ISIC2019 training split, centre {centre}, "
                    f"part {part_no} of {len(parts)}")
            sub_id = store.add_submission(
                conn, hospital_id, {str(c): int(n) for c, n in enumerate(counts) if n}, note)
            folder = store.UPLOADS / f"hospital_{hospital_id}" / f"submission_{sub_id}"
            folder.mkdir(parents=True, exist_ok=True)
            fpath = folder / "features.npz"
            np.savez(fpath,
                     features=np.ascontiguousarray(features[part]),
                     labels=np.ascontiguousarray(labels[part]))
            conn.execute(
                "UPDATE submissions SET n_images = ?, counts = ?, features_path = ? WHERE id = ?",
                (int(len(part)),
                 json.dumps({str(c): int(n) for c, n in enumerate(counts) if n}),
                 str(fpath), sub_id))
        summary.append({"hospital": name, "centre": centre,
                        "n": int(total.sum()), "counts": total})
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rounds", type=int, default=0, help="EARN rounds to run after seeding")
    ap.add_argument("--clear", action="store_true", help="remove previously seeded batches first")
    args = ap.parse_args()

    # A fresh database has no hospitals yet, and submissions point at them.
    store.seed_accounts()
    names = federated.class_names()
    n_classes = len(names)
    features, labels, centres = load_train()

    with store.db() as conn:
        if args.clear:
            print(f"cleared {clear_seeded(conn)} seeded batches")
        existing = conn.execute(
            "SELECT COUNT(*) AS n FROM submissions WHERE note LIKE 'Seeded from%'").fetchone()["n"]
        if existing:
            print(f"{existing} seeded batches are already here - "
                  f"pass --clear to replace them. Nothing done.")
            return 1
        summary = seed(conn, features, labels, centres, n_classes)

    rare = {names[i] for i in federated.RARE_IDS}
    width = max(len(n) for n in names)
    print(f"\nseeded {sum(s['n'] for s in summary):,} cases across {len(summary)} hospitals\n")
    header = "  " + " ".join(f"{s['hospital'].replace('Hospital ', 'H'):>6}" for s in summary)
    print(f"{'':{width}}{header}")
    for ci, cname in enumerate(names):
        marker = "*" if cname in rare else " "
        line = " ".join(f"{s['counts'][ci]:>6,}" for s in summary)
        print(f"{cname:{width}}{marker} {line}")
    print(f"{'total':{width}}  " + " ".join(f"{s['n']:>6,}" for s in summary))
    print(f"\n* rare classes. A hospital earns trust on a disease only once it holds "
          f"{federated.HOLDER_TAU + 0.5:.0f}+ cases of it.")

    if args.rounds:
        with store.db() as conn:
            admin = store.user_by_name(conn, "admin")
            admin_id = admin["id"] if admin else None
            for _ in range(args.rounds):
                out = federated.run_round(conn, admin_id, "earn")
                m = out["metrics"]
                print(f"  round {out['round']:>2}: balanced "
                      f"{m.get('balanced_accuracy', float('nan')):.4f} · rare recall "
                      f"{m.get('rare_recall', float('nan')):.4f} · {out['seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
