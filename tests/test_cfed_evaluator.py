"""Exercise the official scoring and single-use guard exclusively with synthetic data."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/06_eval_test.py"
spec = importlib.util.spec_from_file_location("cfed_evaluation", SCRIPT)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def test_scores_and_bootstrap():
    rng = np.random.default_rng(123)
    y = np.repeat(np.arange(7), 6)
    s = rng.normal(size=(len(y), 7))
    m, pred, loss = ev.metrics(y, s, np.full(7, 1/7))
    assert m["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, pred))
    assert m["macro_F1"] == pytest.approx(f1_score(y, pred, average="macro"))
    assert m["macro_OVR_AUROC"] == pytest.approx(roc_auc_score(y, softmax(s, axis=1), multi_class="ovr"))
    assert m["balanced_NLL"] == pytest.approx(loss.mean())
    ids = np.arange(len(y)) // 2
    paired = np.column_stack([pred == y, pred == y])
    obs, samples = ev.bootstrap(paired, y, ids, 150)
    np.testing.assert_array_equal(samples, ev.bootstrap(paired, y, ids, 150)[1])
    assert np.all(samples[:,:,1] == samples[:,:,0])
    assert obs[:,0].mean() == pytest.approx(m["balanced_accuracy"])


def test_cli_guards_and_completed_outputs(tmp_path, monkeypatch):
    repo, study = tmp_path / "repo", tmp_path / "study"
    (repo / "scripts").mkdir(parents=True)
    shutil.copyfile(SCRIPT, repo / ev.SCRIPT)
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args]).decode().strip()
    git("init", "-q")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    git("add", ".")
    git("commit", "-qm", "Synthetic evaluator")
    commit = git("rev-parse", "HEAD")
    settings = dict(status="locked", team_declarations_complete=True, evaluator_commit=commit,
                    additional_arms=[], development_sources=["development"])
    protocol = repo / "PROTOCOL.md"
    protocol.write_text("Status: LOCKED\n```cfed-lock\n" + json.dumps(settings) + "\n```\n")
    digest = ev.sha(protocol.read_bytes())
    (repo / "README.md").write_text(f"CFED protocol SHA-256: {digest}\n")
    git("add", ".")
    git("commit", "-qm", "Synthetic lock")
    base = protocol.read_bytes()
    protocol.write_bytes(base + b"tampered")
    missing = tmp_path / "missing"
    with pytest.raises(ValueError, match="SHA-256"):
        ev.run(repo, study, missing, missing, 1.0)
    assert not study.exists()
    protocol.write_bytes(base)
    # Use small synthetic lesion identities across 1,512 artificial image IDs.
    n = 1512
    labels = np.arange(n) % 7
    ids = [f"fixture_{i}" for i in range(n)]
    test = pd.DataFrame(dict(image_id=ids, lesion_id=[f"l{k}_{(i//7)%5}" for i,k in enumerate(labels)],
                             dx=[ev.CLASSES[k] for k in labels], dx_type="histo", dataset="external"))
    manifest = tmp_path / "synthetic.csv"
    test.to_csv(manifest, index=False)
    folds = repo / "experiments/cfed/folds.csv"
    folds.parent.mkdir(parents=True)
    test[["dx"]].to_csv(folds, index=False)
    monkeypatch.setattr(ev, "FOLD_SHA", ev.sha(folds.read_bytes()))
    monkeypatch.setattr(ev, "TEST_SHA", ev.sha(manifest.read_bytes()))
    logits = pd.DataFrame(2*np.eye(7)[labels], columns=ev.SCORES).assign(image_id=ids)
    arms = {arm:range(5) for arm in ["M","B1","A-in","B2","C1","CM"]}
    arms.update({"E":[-1], "Ab1-l09":range(3), "Ab1-l10":range(3)})
    export = tmp_path / "export.csv"
    pd.concat([logits.assign(arm=a, seed=s) for a, seeds in arms.items() for s in seeds]).to_csv(export, index=False)
    ev.run(repo, study, manifest, export, 1.0)
    result = study / "official-test-evaluation"
    table = pd.read_csv(result / "paired_intervals.csv")
    assert table.loc[table.contrast.eq("M-B1"), ["estimate","low","high"]].values.tolist() == [[0.,0.,0.]]
    assert (result / "completed.json").exists()
    with pytest.raises(ValueError, match="unblinding"):
        ev.run(repo, study, missing, missing, 1.0)
