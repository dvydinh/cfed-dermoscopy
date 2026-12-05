"""Verify the released CFED experiment and regenerate results on CPU."""
import argparse
import gzip
import importlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from cfed_workflow import check_prelock, pilot_results
from cfed_targets import CLASSES, ROOT, STUDY, build_targets, receipts, sha

ev = importlib.import_module("06_eval_test")
OFFICIAL = STUDY / "official"


def verify_runs(dev, runs):
    path = STUDY / "development-report/checkpoint_inventory.csv"
    if sha(path.read_bytes()) != "dea383dabcf816042f6a7ab5f4ecb1155243d69e3c9120bab975be46c375d789":
        raise ValueError("Checkpoint inventory hash mismatch")
    inventory = pd.read_csv(path).set_index("name")
    pilot_sha = sha((STUDY / "prelock/pilot/cfed_pilot.py").read_bytes())
    if not inventory.index.is_unique or set(runs) != set(inventory.index):
        raise ValueError("Checkpoint inventory mismatch")
    targets, posteriors, temperature = build_targets(dev, STUDY / "evidence", runs)
    for name, run in runs.items():
        row = inventory.loc[name]
        recipe = run["recipe"]
        expected = targets.get(row.arm)
        digest = sha(expected.tobytes()) if expected is not None else None
        if (row.sha256 != run["checkpoint_sha256"] or row.status != "PASS"
                or recipe["classes"] != CLASSES or recipe["seed"] != row.seed
                or recipe["epochs"] != row.expected_epochs or recipe["targets"] != digest
                or recipe["pilot_source_sha256"] != pilot_sha
                or not np.isclose(run["epoch_seconds_total"] / 3600, row.training_hours)
                or recipe["folds_sha256"] != ev.FOLD_SHA):
            raise ValueError(f"Training receipt mismatch for {name}")
        if row.role == "student" and recipe["images"] != sha("\n".join(dev.image_id).encode()):
            raise ValueError(f"Development IDs differ for {name}")
    print("Verified all 60 training records and eight soft-target arrays.")
    return posteriors, temperature


def replay(out):
    receipt = json.loads((OFFICIAL / "completed.json").read_text())
    protocol = (ROOT / "PROTOCOL.md").read_bytes()
    raw = gzip.decompress((OFFICIAL / "per_image_scores.csv.gz").read_bytes())
    manifest = (OFFICIAL / "test_manifest.csv").read_bytes()
    if sha(protocol) != receipt["protocol_sha256"] or sha(raw) != receipt["predictions_sha256"]:
        raise ValueError("Protocol or prediction hash mismatch")
    if sha(manifest) != receipt["test_sha256"] or sha(manifest) != ev.TEST_SHA:
        raise ValueError("Test manifest mismatch")
    if sha(Path(ev.__file__).read_bytes()) != "aa6eca0f9f54f5ae0d160adad2eb41e76693d5698de107733ab1b321ef04c2a1":
        raise ValueError("Frozen evaluator bytes differ")
    settings = json.loads(protocol.decode().split("```cfed-lock\n")[1].split("\n```")[0])
    if settings["evaluator_commit"] != receipt["evaluator_commit"]:
        raise ValueError("Evaluation revision mismatch")
    dev = check_prelock()
    pilot_results()
    posteriors, temperature = verify_runs(dev, receipts())
    np.testing.assert_allclose(temperature, receipt["temperature"], rtol=1e-7)
    scores = pd.read_csv(io.BytesIO(raw))
    test = pd.read_csv(io.BytesIO(manifest))
    if len(scores) != 77112 or scores.duplicated(["image_id", "arm", "seed"]).any():
        raise ValueError("Incorrect number of unique prediction rows")
    if not (set(test.image_id).isdisjoint(dev.image_id) and set(test.lesion_id).isdisjoint(dev.lesion_id)):
        raise ValueError("Test/development identifier overlap")
    if not np.isfinite(scores[ev.SCORES].to_numpy()).all():
        raise ValueError("Non-finite official scores")
    s4 = STUDY / "s4-source-audit/s4_image_ids.csv"
    if (sha(s4.read_bytes()) != "1acf409bae9de6365b8501874ce091a0b3f7e6798e2959ccd83d7c49472e8378"
            or set(pd.read_csv(s4).image_id) != set(test.loc[test.dataset == "external", "image_id"])):
        raise ValueError("External-source subset mismatch")
    audit = pd.read_csv(STUDY / "prelock/reviewed_pairs.csv")
    if len(audit) != 349 or not audit.decision.eq("different").all():
        raise ValueError("Unexpected overlap review")
    prior = dev.dx.value_counts().reindex(CLASSES).to_numpy() / len(dev)
    ev.evaluate(test, scores, prior, receipt["temperature"], settings["development_sources"], out)
    for name in ("metrics_by_seed.csv", "paired_intervals.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(out / name), pd.read_csv(OFFICIAL / name),
                                      check_exact=False, rtol=1e-8, atol=1e-10)
    contrasts = pd.read_csv(out / "paired_intervals.csv")
    print(contrasts[contrasts.quantity == "BA_pp"].to_string(index=False))
    print("All seed metrics and paired intervals agree with the original evaluation.")
    return dev, posteriors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for the replay and manuscript assets")
    parser.add_argument("--paper", action="store_true", help="Render tables and figures under OUTPUT/paper")
    args = parser.parse_args()
    if args.paper and not args.output:
        parser.error("--paper requires --output")
    if args.output is None:
        with tempfile.TemporaryDirectory() as tmp:
            replay(Path(tmp))
        return
    out = args.output.resolve()
    if out.exists() or out.is_relative_to(STUDY):
        parser.error("Select a new output directory outside experiments/cfed")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp) / "results"
        staging.mkdir()
        dev, posteriors = replay(staging)
        if args.paper:
            from cfed_report import render
            render(staging, dev, posteriors)
        staging.rename(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
