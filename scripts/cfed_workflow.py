"""Shared entry points for the CFED notebooks. Review mode reads archived records only."""
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd

from cfed_targets import ROOT, STUDY, development, receipts, sha

STAGES = {
    "teachers": ("T",),
    "students": ("B0", "B1", "B2", "A-in", "M", "C1", "CM"),
    "long": ("B1-long",),
    "mix": ("Ab1-l09", "Ab1-l10"),
    "evidence": ("Ab2", "Ab3"),
}


def stage_records(stage, seeds=None):
    """Match a queue against the completed training records, without consulting test labels."""
    arms = STAGES[stage]
    inventory = STUDY / "development-report/checkpoint_inventory.csv"
    if sha(inventory.read_bytes()) != "dea383dabcf816042f6a7ab5f4ecb1155243d69e3c9120bab975be46c375d789":
        raise ValueError("Unexpected inventory hash")
    frame = pd.read_csv(inventory)
    frame = frame.loc[frame.arm.isin(arms)].copy()
    if seeds is not None:
        if not seeds or not set(seeds) <= set(frame.seed):
            raise ValueError(f"Invalid seed selection for {stage}")
        frame = frame[frame.seed.isin(seeds)].copy()
    by_name = receipts()
    for row in frame.itertuples():
        run = by_name[row.name]
        record = run["recipe"]
        if (run["checkpoint_sha256"] != row.sha256 or row.status != "PASS"
                or record["seed"] != row.seed or record["epochs"] != row.expected_epochs
                or not np.isclose(row.training_hours, run["epoch_seconds_total"] / 3600)):
            raise ValueError(f"Training record mismatch for {row.name}")
    frame["final_loss"] = [by_name[key]["final_loss"] for key in frame.name]
    if not np.isfinite(frame.final_loss).all():
        raise ValueError("Non-finite recorded loss")
    return frame.sort_values(["seed", "arm"]).reset_index(drop=True)


def storage(run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
        raise ValueError("Invalid run identifier")
    if "google.colab" in sys.modules:
        from google.colab import drive
        if not Path("/content/drive/MyDrive").is_dir():
            drive.mount("/content/drive")
        base = Path("/content/drive/MyDrive/DUG-CPF")
        return base / "data", base / "results/cfed/replications" / run_id
    return ROOT / "data", ROOT / "runs" / run_id


def prepare_timm():
    """Install the recorded timm revision in Colab when needed."""
    if "google.colab" in sys.modules:
        from importlib.metadata import PackageNotFoundError, version
        try:
            installed = version("timm")
        except PackageNotFoundError:
            installed = None
        if installed != "1.0.32":
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm==1.0.32"], check=True)


def run_training(stage, run_id, seeds=None, fresh=False, image_dir=None):
    """Invoke the portable GPU trainer only on explicit request."""
    images, output = storage(run_id)
    if image_dir:
        images = Path(image_dir).expanduser().resolve()
    if not images.is_dir():
        raise FileNotFoundError(images)
    prepare_timm()
    if stage == "pilot":
        sys.path.insert(0, str(STUDY / "prelock/pilot"))
        from cfed_pilot import Pilot
        pilot = Pilot(STUDY / "folds.csv", images, output / "pilot", workers=2)
        pilot.train_teachers()
        pilot.diagnose_targets()
        pilot.run_students()
        return
    names = stage_records(stage, seeds).name.tolist()
    command = [sys.executable, "-u", str(ROOT / "scripts/train_cfed.py"), "--images", str(images),
               "--output", str(output), "--runs", *names]
    if fresh and stage != "teachers":
        command.append("--fresh-teachers")
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def pilot_results():
    folder = STUDY / "prelock/pilot"
    score = pd.read_csv(folder / "pilot_scores.csv")
    expected = json.loads((folder / "pilot_gate.json").read_text())
    conv = score[score.run.str.startswith(("B1_", "M_"))]
    means = conv.groupby("lambda")[["balanced_accuracy", "balanced_nll"]].mean()
    weight = max((0.5, 0.9), key=lambda w: means.loc[w, "balanced_accuracy"])
    rates = score[score.run.str.startswith("C1_") & score.seed.eq(0)]
    rate = rates.loc[rates.balanced_accuracy.idxmax(), "learning_rate"]
    compact = score[score.run.str.startswith(("C1_", "CM_")) & score.learning_rate.eq(rate)]
    mobile = compact.groupby("lambda").balanced_accuracy.mean()
    delta = means.loc[weight] - means.loc[0]
    diff = [100 * delta.balanced_accuracy, delta.balanced_nll, 100 * (mobile[weight] - mobile[0])]
    np.testing.assert_allclose(diff, [expected[k] for k in ("convnext_delta_BA_pp",
                               "convnext_delta_balanced_NLL", "compact_delta_BA_pp")])
    if weight != expected["lambda"] or rate != expected["compact_lr"]:
        raise ValueError("Pilot setting mismatch")
    if bool(diff[0] >= 1 and diff[1] < 0) != expected["G1a"] or bool(diff[2] >= 2) != expected["G1b"]:
        raise ValueError("Pilot gate mismatch")
    return score, expected


def check_prelock():
    folder = STUDY / "prelock"
    for line in (folder / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if sha((folder / name).read_bytes()) != digest:
            raise ValueError(f"Pre-lock artifact changed: {name}")
    return development()
