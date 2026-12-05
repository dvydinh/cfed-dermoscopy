"""Locate original checkpoints and verify their contents without scoring any images."""
import argparse
import hashlib
from pathlib import Path

from cfed_targets import development, receipts


def verify(path, record, dev):
    import torch

    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != record["checkpoint_sha256"]:
            raise ValueError(f"Digest mismatch for {path}")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    recipe = record["recipe"]
    if state["epoch"] != recipe["epochs"] or state["recipe"] != recipe:
        raise ValueError(f"Checkpoint recipe mismatch for {path}")
    if record["name"].startswith("teacher_"):
        held = dev[f"fold_r{record['repeat']}"] == record["fold"]
        trained = set(state["train_lesions"])
        if trained != set(dev.loc[~held, "lesion_id"]) or trained.intersection(dev.loc[held, "lesion_id"]):
            raise ValueError(f"Teacher exposure mismatch for {path}")
        return int(held.sum())
    return 0


def main():
    runs = receipts()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", choices=[*runs, "teachers", "all"], default=["M_s0"])
    parser.add_argument("--directory", type=Path, help="Verify original RUN_NAME.pt files recursively")
    args = parser.parse_args()
    teachers = {name for name in runs if name.startswith("teacher_")}
    selected = set(args.runs)
    if "all" in selected:
        selected = set(runs)
    if "teachers" in selected:
        selected = (selected - {"teachers"}) | teachers
    if args.directory is None:
        for name in sorted(selected):
            print(name, runs[name]["checkpoint_sha256"], runs[name]["checkpoint_url"])
        return
    dev = development()
    coverage = 0
    for name in sorted(selected):
        files = list(args.directory.rglob(name + ".pt"))
        if len(files) != 1:
            raise ValueError(f"Expected one {name}.pt under {args.directory}, found {len(files)}")
        coverage += verify(files[0], runs[name], dev)
        print(f"Verified {name}", flush=True)
    if teachers <= selected:
        if coverage != 2 * len(dev):
            raise ValueError("Unexpected held-out coverage")
        print(f"U6 verified from checkpoint contents for {coverage:,} image-partition pairs.")


if __name__ == "__main__":
    main()
