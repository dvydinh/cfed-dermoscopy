"""CFED invariants on the released partitions, receipts and synthetic inputs."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cfed_targets import STUDY, development, fit_temperature, receipts, sha


def test_u1_u6_lesion_groups_and_teacher_ids():
    dev = development()
    assert len(dev) == dev.image_id.nunique() == 10015
    assert dev.lesion_id.nunique() == 7470
    assert dev.groupby("lesion_id").dx.nunique().max() == 1
    records = receipts()
    for column in ["fold_r0", "fold_r1"]:
        assert set(dev[column]) == set(range(5))
        assert dev.groupby("lesion_id")[column].nunique().eq(1).all()
        for fold in range(5):
            held = dev[column].eq(fold)
            train = dev[~held]
            assert set(train.lesion_id).isdisjoint(dev[held].lesion_id)
            support = dev[held].groupby("dx").lesion_id.nunique()
            assert support["df"] >= 12 and support["vasc"] >= 15
            name = f"teacher_{column[-2:]}_f{fold}"
            assert records[name]["recipe"]["images"] == sha("\n".join(train.image_id).encode())


def test_u2_to_u5_training_objectives():
    import torch
    from torch.nn import functional as F
    from train_cfed import training_loss

    g = torch.Generator().manual_seed(2026)
    scores = torch.randn(11, 7, generator=g, dtype=torch.float64, requires_grad=True)
    labels = torch.arange(11) % 7
    onehot = F.one_hot(labels, 7).double()
    prior = torch.arange(1, 8, dtype=torch.float64) / 28
    logp = prior.log()
    target = torch.randn(11, 7, generator=g, dtype=torch.float64).softmax(1)
    close = torch.testing.assert_close
    close(training_loss("B0", scores, labels, logp), F.cross_entropy(scores, labels))
    hard = training_loss("B1", scores, labels, logp)
    close(training_loss("M", scores, onehot, logp), hard)
    close(hard, F.cross_entropy(scores + logp, labels))
    loss = training_loss("M", scores, target, logp)
    grad, = torch.autograd.grad(loss, scores)
    close(grad * len(scores), (scores + logp).softmax(1) - target)
    shift = torch.randn(11, 1, generator=g, dtype=scores.dtype)
    close(training_loss("M", scores + shift, target, logp), loss)
    close(((target / prior).log() + logp).softmax(1), target)
    kd = (target * (target.log() - (scores / 4).log_softmax(1))).sum(1).mean()
    packed = torch.cat([labels[:, None], target], dim=1)
    close(training_loss("B2", scores, packed, logp), 0.1 * hard + 14.4 * kd)


def test_u7_u11_archived_canary_and_short_runs():
    checks = STUDY / "checks"
    canary = json.loads((checks / "U7.json").read_text())
    assert canary["folds_sha256"] == sha((STUDY / "folds.csv").read_bytes())
    assert {r["partition"] for r in canary["results"]} == {0, 1}
    for result in canary["results"]:
        assert abs(result["OOF_BA"] - 1/7) <= 0.03
        assert result["in_sample_BA"] > 1/7 + 0.03
    traces = json.loads(next(checks.glob("U11-*.json")).read_text())
    assert traces["pilot_source_sha256"] == sha((STUDY / "prelock/pilot/cfed_pilot.py").read_bytes())
    assert len(traces["first_loss_trace"]) == 8
    assert traces["first_loss_trace"] == traces["second_loss_trace"]


@pytest.mark.parametrize("temperature", [0.7, 2.0])
def test_u8_temperature(temperature):
    # Each block has exactly the specified label frequencies. Cyclic shifts give a uniform prior.
    p = np.array([40, 20, 15, 10, 7, 5, 3])
    counts = np.stack([np.roll(p, k) for k in range(7)])
    scores = np.repeat(temperature * np.log(counts / 100), 100, axis=0)
    labels = np.concatenate([np.repeat(np.arange(7), row) for row in counts])
    fitted, _ = fit_temperature(scores, labels)
    assert abs(fitted - temperature) < 0.02


def test_u13_exact_discrete_identities():
    rng = np.random.default_rng(7)
    prior, p, teacher = rng.dirichlet(np.ones(7), 3)
    b = softmax(np.log(p / prior))
    close = np.testing.assert_allclose
    close(softmax(np.log(b * prior)), p)
    omega = 1 / (7 * (b @ prior))
    losses = -np.log(rng.dirichlet(np.ones(7)))
    close(p @ (losses / (7 * prior)), omega * (b @ losses))
    labels = np.eye(7)
    close((labels @ losses) / (7 * (labels @ prior)), losses / (7 * prior))
    for weight in (0, 0.5, 0.9, 1):
        q = (1 - weight) * labels + weight * teacher
        mean = p @ q
        close(mean, (1 - weight) * p + weight * teacher)
        close(softmax(np.log(mean / prior) + np.log(prior)), mean)
        close((q - mean).T @ (p[:, None] * (q - mean)),
              (1 - weight)**2 * (np.diag(p) - np.outer(p, p)), atol=1e-14)
        close(np.abs(q - labels).sum(1), 2 * weight * (1 - teacher))
    # Invert the stationary focal link and check that its logit gradient vanishes.
    gamma = 1.5
    q = teacher
    derivative = gamma * (1-q)**(gamma-1) * np.log(q) - (1-q)**gamma / q
    phi = q / ((1-q)**gamma - gamma * q * (1-q)**(gamma-1) * np.log(q))
    a = (phi / phi.sum()) * derivative * q
    close(a - q * a.sum(), np.zeros(7), atol=1e-14)


def test_notebook_queues_cover_each_fit_once():
    from cfed_workflow import STAGES, stage_records
    names = [name for stage in STAGES for name in stage_records(stage).name]
    assert len(names) == len(set(names)) == 60
    assert set(names) == set(receipts())
    assert len(stage_records("students", [0])) == 7
    with pytest.raises(ValueError):
        stage_records("long", [4])


def test_pilot_selection_and_held_out_cohort():
    from cfed_workflow import check_prelock, pilot_results
    frame = check_prelock()
    assert (frame.fold_r0 == 4).sum() == 1977
    scores, gate = pilot_results()
    assert len(scores) == 12
    assert gate["G1a"] and not gate["G1b"]
    assert (gate["lambda"], gate["compact_lr"]) == (0.5, 0.001)
