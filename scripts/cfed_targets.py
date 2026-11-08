"""Reconstruct student targets from lesion-grouped teacher exports on CPU."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "experiments/cfed"
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def development():
    path = STUDY / "folds.csv"
    if sha(path.read_bytes()) != "248fae495d7857a275bec64a6536bfae607f60add68c654e74e5c31e25200a13":
        raise ValueError("Unexpected development folds")
    frame = pd.read_csv(path).sort_values("image_id").reset_index(drop=True)
    frame["label"] = frame.dx.map(CLASSES.index)
    return frame


def receipts():
    records = [json.loads(line) for line in (STUDY / "runs.jsonl").read_text().splitlines()]
    runs = {record["name"]: record for record in records}
    if len(records) != len(runs) or len(runs) != 60:
        raise ValueError("Expected 60 unique training records")
    return runs


def fit_temperature(scores, labels):
    counts = np.bincount(labels, minlength=len(CLASSES))
    if (counts == 0).any():
        raise ValueError("Calibration requires all classes")
    log_prior = np.log(counts / counts.sum())

    def nll(log_t):
        log_p = log_softmax(scores / np.exp(log_t) + log_prior, axis=1)
        return -log_p[np.arange(len(labels)), labels].mean()

    fit = minimize_scalar(nll, bounds=np.log([0.05, 20.0]), method="bounded")
    if not fit.success:
        raise RuntimeError(fit.message)
    return float(np.exp(fit.x)), log_prior


def teacher_evidence(dev, directory, records):
    ids = dev.image_id.to_numpy(dtype=str)
    shape = (len(dev), len(CLASSES))
    held_sum, seen_sum, kd_sum = (np.zeros(shape) for _ in range(3))
    single = np.full(shape, np.nan)
    votes = np.zeros(len(dev), dtype=int)
    for repeat in range(2):
        for fold in range(5):
            name = f"teacher_r{repeat}_f{fold}"
            held = dev[f"fold_r{repeat}"].eq(fold).to_numpy()
            rec = records[name]
            path = directory / f"{name}.npz"
            if rec["recipe"]["images"] != sha("\n".join(ids[~held]).encode()):
                raise ValueError(f"Training ID mismatch for {name}")
            if sha(path.read_bytes()) != rec["predictions_sha256"]:
                raise ValueError(f"Teacher export mismatch for {name}")
            with np.load(path, allow_pickle=False) as z:
                np.testing.assert_array_equal(z["image_ids"], ids)
                if z["checkpoint_sha"].item() != rec["checkpoint_sha256"]:
                    raise ValueError(f"Checkpoint mismatch for {name}")
                probs = z["mean_view_probabilities"].astype(np.float64)
                logits = z["identity_logits"].astype(np.float64)
            if (probs.shape != shape or logits.shape != shape or (probs < 0).any()
                    or not np.isfinite(logits).all() or not np.isfinite(probs).all()):
                raise ValueError(f"Invalid teacher scores for {name}")
            np.testing.assert_allclose(probs.sum(1), 1, atol=1e-5, rtol=0)
            held_sum[held] += probs[held]
            seen_sum[~held] += probs[~held]
            kd_sum[~held] += softmax(logits[~held] / 4.0, axis=1)
            votes += held
            if repeat == 0:
                single[held] = log_softmax(logits[held], axis=1)
    if not (votes == 2).all() or not np.isfinite(single).all():
        raise ValueError("Incomplete out-of-fold coverage")
    honest = np.log(np.maximum(held_sum / 2, 1e-300))
    seen = np.log(np.maximum(seen_sum / 8, 1e-300))
    return honest, seen, single, kd_sum / 8


def build_targets(dev, directory, records):
    honest, seen, single, kd = teacher_evidence(dev, directory, records)
    labels = dev.label.to_numpy(dtype=int)
    posteriors = {a: np.empty_like(honest) for a in ("M", "A-in", "Ab2", "Ab3")}
    for fold in range(5):
        held = dev.fold_r0.eq(fold).to_numpy()
        t, prior = fit_temperature(honest[~held], labels[~held])
        single_t, _ = fit_temperature(single[~held], labels[~held])
        posteriors["M"][held] = softmax(honest[held] / t + prior, axis=1)
        posteriors["A-in"][held] = softmax(seen[held] / t + prior, axis=1)
        posteriors["Ab2"][held] = softmax(single[held] / single_t + prior, axis=1)
        posteriors["Ab3"][held] = softmax(honest[held] + prior, axis=1)
    anchor = np.eye(len(CLASSES))[labels]
    targets = {a: ((anchor + p) * 0.5).astype(np.float32) for a, p in posteriors.items()}
    targets["CM"] = targets["M"]
    targets["Ab1-l09"] = ((1 - 0.9) * anchor + 0.9 * posteriors["M"]).astype(np.float32)
    targets["Ab1-l10"] = posteriors["M"].astype(np.float32)
    targets["B2"] = np.column_stack((labels, kd)).astype(np.float32)
    for arm, target in targets.items():
        probs = target[:, 1:] if arm == "B2" else target
        np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6, rtol=0)
    return targets, posteriors, fit_temperature(honest, labels)[0]
