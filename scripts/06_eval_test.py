"""Single-use CFED scoring of frozen, label-blind per-image logits. See experiments/cfed/evaluation.md."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd
from scipy.special import log_softmax, softmax
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
SCORES = ["score_" + c for c in CLASSES]
MALIGNANT = [0, 1, 4]
REPO = Path(__file__).resolve().parents[1]
SCRIPT = "scripts/06_eval_test.py"
STUDY = Path("/content/drive/MyDrive/DUG-CPF/results/cfed")
MANIFEST = STUDY / "protocol-preflight/20261214T005227907626Z/test_manifest.csv"
TEST_SHA = "de8a4124b8423a6c2c4c9a3e3fc5a4e46193b9a03c80fed65cb2446494f34002"
FOLD_SHA = "248fae495d7857a275bec64a6536bfae607f60add68c654e74e5c31e25200a13"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def read_lock(repo):
    path = repo / "PROTOCOL.md"
    raw = path.read_bytes()
    digest = sha(raw)
    readme = git(repo, "show", "HEAD:README.md").decode()
    require(re.findall(r"^CFED protocol SHA-256: ([0-9a-f]{64})$", readme, re.M) == [digest],
            "Protocol SHA-256 differs from the committed README.")
    require(git(repo, "show", "HEAD:PROTOCOL.md") == raw, "Uncommitted protocol.")
    require(re.search(r"^Status: LOCKED\b", raw.decode(), re.M), "Protocol still in draft.")
    blocks = re.findall(r"^```cfed-lock\n(.*?)\n```$", raw.decode(), re.M | re.S)
    require(len(blocks) == 1, "Expected one cfed-lock block.")
    lock = json.loads(blocks[0])
    require(lock["status"] == "locked" and lock["team_declarations_complete"] is True,
            "Protocol or team declarations pending.")
    commit = lock["evaluator_commit"]
    require(re.fullmatch("[0-9a-f]{40}", commit), "Invalid evaluator commit.")
    git(repo, "merge-base", "--is-ancestor", commit, "HEAD")
    require(git(repo, "show", f"{commit}:{SCRIPT}") == (repo / SCRIPT).read_bytes(),
            "Evaluator differs from the frozen commit.")
    return lock, digest


def metrics(y, s, prior, temperature=1.0):
    # Balanced evidence determines classification. Restore the training prior only for ECE.
    balanced = log_softmax(s / temperature, axis=1)
    pred = s.argmax(axis=1)
    logloss = -balanced[np.arange(len(y)), y]
    prob = softmax(s / temperature + np.log(prior), axis=1)
    conf = prob.max(axis=1)
    bins = np.searchsorted(np.linspace(0, 1, 16)[1:], conf, side="left")
    ece = np.abs(np.bincount(bins, weights=(prob.argmax(axis=1) == y) - conf)).sum() / len(y)
    present = np.unique(y)
    recall = np.array([(pred[y == k] == k).mean() if k in present else np.nan for k in range(7)])
    malignant = np.isin(y, MALIGNANT)
    auc = np.mean([roc_auc_score(y == k, balanced[:, k]) for k in present]) if len(present) == 7 else np.nan
    result = dict(images=len(y), classes=len(present), balanced_accuracy=np.nanmean(recall),
                  macro_F1=f1_score(y, pred, labels=present, average="macro", zero_division=0),
                  macro_OVR_AUROC=auc, balanced_NLL=np.mean([logloss[y == k].mean() for k in present]),
                  ECE_15=ece, tail_recall=recall[[0, 3, 6]].mean(),
                  malignant_recall=recall[MALIGNANT].mean(),
                  malignant_AUROC=roc_auc_score(malignant, np.exp(balanced[:, MALIGNANT]).sum(axis=1))
                  if malignant.any() and not malignant.all() else np.nan)
    return result, pred, logloss


def bootstrap(correct, y, lesions, draws=10000):
    """One class-stratified lesion draw shared by every arm and seed."""
    rng = np.random.default_rng(2026)
    samples = np.empty((draws, 7, correct.shape[1]))
    observed = np.empty((7, correct.shape[1]))
    for k in range(7):
        rows = y == k
        values = correct[rows]
        groups, index, count = np.unique(lesions[rows], return_inverse=True, return_counts=True)
        totals = np.zeros((len(groups), values.shape[1]))
        np.add.at(totals, index, values)
        observed[k] = values.mean(axis=0)
        for start in range(0, draws, 128):
            picked = rng.integers(len(groups), size=(min(128, draws-start), len(groups)))
            samples[start:start+len(picked), k] = totals[picked].sum(axis=1) / count[picked].sum(axis=1)[:, None]
    return observed, samples


def evaluate(test, predictions, prior, temperature, sources, out):
    test = test.set_index("image_id").sort_index()
    require(test.index.is_unique, "Duplicate test image ID.")
    y = test.dx.map(dict(zip(CLASSES, range(7)))).to_numpy(dtype=int)
    require(set(y) == set(range(7)), "Test class support mismatch.")
    require(test.lesion_id.notna().all() and test.groupby("lesion_id").dx.nunique().max() == 1,
            "Invalid lesion strata.")
    subsets = {"overall": np.ones(len(test), dtype=bool)}
    if "dx_type" in test:
        subsets["histopathology"] = test.dx_type.fillna("").str.strip().str.lower().isin(
            ["histo", "histopathology"]).to_numpy()
    if "dataset" in test and sources:
        site = test.dataset.fillna("").str.strip().str.casefold()
        subsets["unseen_source"] = (site.ne("") & ~site.isin({s.strip().casefold() for s in sources})).to_numpy()

    records, cms, correct, loss_m, run_correct = [], [], {}, [], {}
    for (arm, seed), group in predictions.groupby(["arm", "seed"], sort=True):
        scores = group.set_index("image_id")
        require(scores.index.sort_values().equals(test.index), f"Image IDs differ for {arm}/{seed}.")
        s = scores.loc[test.index, SCORES].to_numpy(dtype=float)
        pred = s.argmax(axis=1)
        run_correct[arm, seed] = pred == y
        correct.setdefault(arm, []).append(pred == y)
        if arm in {"M", "B1"}:
            cms.append(pd.DataFrame(confusion_matrix(y, pred, labels=range(7)), columns=CLASSES)
                       .assign(arm=arm, seed=seed, true_class=CLASSES))
        for subset, rows in subsets.items():
            if not rows.any():
                continue
            m, _, loss = metrics(y[rows], s[rows], prior)
            if subset == "overall" and arm == "M":
                loss_m.append(loss)
            if arm in {"B0", "B1", "B1-long", "C1", "Ab5"}:
                calibrated, _, _ = metrics(y[rows], s[rows], prior, temperature)
                m.update(ECE_15_Tstar=calibrated["ECE_15"], balanced_NLL_Tstar=calibrated["balanced_NLL"])
            records.append(dict(arm=arm, seed=seed, subset=subset, **m))
    scores = pd.DataFrame(records)
    scores.to_csv(out / "metrics_by_seed.csv", index=False)
    scores.groupby(["arm", "subset"]).agg({k: ["mean", "std"] for k in scores.columns
                                           if k not in {"arm", "seed", "subset", "images", "classes"}}).to_csv(
                                               out / "metrics_summary.csv")
    pd.DataFrame([dict(arm=arm, seed=seed, dx=dx, recall=arr[y == k].mean(),
                            images=int((y == k).sum())) for (arm, seed), arr in run_correct.items()
                  for k, dx in enumerate(CLASSES)]).to_csv(out / "recall_by_seed.csv", index=False)
    pd.concat(cms).to_csv(out / "confusion_by_seed.csv", index=False)
    (out / "subset_support.json").write_text(json.dumps({k: int(v.sum()) for k, v in subsets.items()}))

    arms = list(correct)
    matrix = np.column_stack([np.mean(correct[a], axis=0) for a in arms])
    obs, boot = bootstrap(matrix, y, test.lesion_id.to_numpy())
    ba, draws = obs.mean(axis=0), boot.mean(axis=1)
    contrasts = []
    def add(label, quantity, estimate, values):
        lo, hi = np.quantile(values, [0.025, 0.975])
        contrasts.append(dict(contrast=label, quantity=quantity, estimate=estimate, low=lo, high=hi))
    for a, b in [("M","B1"), ("M","A-in"), ("CM","C1"), ("CM","B1"), ("M","B2"), ("E","B1")]:
        i, j = arms.index(a), arms.index(b)
        add(f"{a}-{b}", "BA_pp", 100*(ba[i]-ba[j]), 100*(draws[:,i]-draws[:,j]))
        if (a,b) == ("M","B1"):
            for k, dx in enumerate(CLASSES):
                add(f"M-B1/{dx}", "recall_pp", 100*(obs[k,i]-obs[k,j]), 100*(boot[:,k,i]-boot[:,k,j]))
    e, b, m = map(arms.index, ["E","B1","M"])
    denominator = draws[:,e]-draws[:,b]
    lo, hi = np.quantile(denominator, [0.025, 0.975])
    if not lo <= 0 <= hi and ba[e] != ba[b] and np.all(denominator != 0):
        add("retention", "ratio", (ba[m]-ba[b])/(ba[e]-ba[b]), (draws[:,m]-draws[:,b])/denominator)
    pd.DataFrame(contrasts).to_csv(out / "paired_intervals.csv", index=False)
    failures = test[["lesion_id", "dx"]].assign(mean_M_loss=np.mean(loss_m, axis=0))
    failures.nlargest(20, "mean_M_loss").to_csv(out / "largest_M_losses.csv")
    paired_errors = np.stack([run_correct["B1",s] & ~run_correct["M",s] for s in range(5)])
    failures.loc[paired_errors.mean(axis=0) > 0.5].to_csv(out / "majority_paired_errors.csv")


def run(repo, study, manifest, export, temperature):
    lock, protocol_sha = read_lock(repo)
    out = study / "official-test-evaluation"
    log = out / "unblinding.json"
    require(not log.exists(), "An unblinding record already exists.")
    require(np.isfinite(temperature) and temperature > 0, "Invalid development temperature.")
    folds = (repo / "experiments/cfed/folds.csv").read_bytes()
    require(sha(folds) == FOLD_SHA, "Development folds changed.")
    support = pd.read_csv(io.BytesIO(folds)).dx.value_counts().reindex(CLASSES)
    prior = (support / support.sum()).to_numpy()
    raw = export.read_bytes()
    predictions = pd.read_csv(io.BytesIO(raw), dtype={"image_id": str, "arm": str, "seed": int})
    require(set(predictions.columns) == {"image_id", "arm", "seed", *SCORES}, "Unexpected score columns.")
    require(not predictions.isna().any().any() and np.isfinite(predictions[SCORES]).all().all(),
            "Missing or non-finite predictions.")
    counts = predictions.groupby(["arm","seed"]).image_id.nunique()
    roster = {a: list(range(5)) for a in ("B1","M","A-in","CM","C1","B2")}
    roster.update({"E":[-1], "Ab1-l09":[0,1,2], "Ab1-l10":[0,1,2]})
    extra = {"B0":5, "B1-long":3, "Ab2":3, "Ab3":3, "Ab4":3, "Ab5":3}
    additional = lock["additional_arms"]
    require(isinstance(additional, list) and len(additional) == len(set(additional)),
            "Invalid extra arm list.")
    cut_sequence = ["Ab3", "Ab2", "B0", "B1-long"]
    retained = [arm for arm in cut_sequence if arm in additional]
    require(retained == cut_sequence[len(cut_sequence)-len(retained):],
            "Optional arms violate the protocol cut order.")
    require(not ({"Ab4", "Ab5"} & set(additional)) or len(retained) == len(cut_sequence),
            "Tier 2 retained after a core budget cut.")
    for arm in additional:
        require(arm in extra, f"Unexpected arm: {arm}")
        if arm != "Ab3" or (temperature < 0.9 or temperature > 1.1):
            roster[arm] = list(range(extra[arm]))
    require(set(counts.index) == {(a,s) for a,seeds in roster.items() for s in seeds}, "Arm/seed mismatch.")
    require(counts.eq(1512).all() and len(predictions) == 1512*len(counts)
            and predictions.image_id.nunique() == 1512, "Incomplete paired score export.")
    sources = lock["development_sources"]
    require(isinstance(sources, list) and all(isinstance(s, str) and s.strip() for s in sources),
            "Invalid development source list.")
    test_bytes = manifest.read_bytes()
    require(sha(test_bytes) == TEST_SHA, "Official manifest hash mismatch.")
    ids = pd.read_csv(io.BytesIO(test_bytes), usecols=["image_id"]).image_id
    require(ids.is_unique and set(ids) == set(predictions.image_id), "Official image IDs differ.")
    out.mkdir(parents=True, exist_ok=True)
    event = dict(protocol_sha256=protocol_sha, evaluator_commit=lock["evaluator_commit"],
                 predictions_sha256=sha(raw), test_sha256=TEST_SHA, temperature=temperature,
                 started_utc=datetime.now(timezone.utc).isoformat())
    with log.open("x") as f:
        json.dump(event, f, indent=2)
    (out / "per_image_scores.csv").write_bytes(raw)
    evaluate(pd.read_csv(io.BytesIO(test_bytes)), predictions, prior, temperature, sources, out)
    (out / "completed.json").write_text(json.dumps({**event, "completed_utc": datetime.now(timezone.utc).isoformat()}))
    print(f"[SAVED] {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--development-temperature", required=True, type=float)
    args = parser.parse_args()
    run(REPO, STUDY, MANIFEST, args.predictions, args.development_temperature)
