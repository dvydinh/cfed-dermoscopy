"""Export label-blind CFED scores on Colab, then invoke the frozen single-use evaluator."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import log_softmax, logsumexp
import timm
import torch
from torch.utils.data import DataLoader, Dataset

scorer = importlib.import_module("06_eval_test")
ROOT = scorer.STUDY
REPO = scorer.REPO
sys.path.insert(0, str(REPO / "experiments/cfed/prelock/pilot"))
from cfed_pilot import build_transforms, CONVNEXT, MOBILENET

INV = "dea383dabcf816042f6a7ab5f4ecb1155243d69e3c9120bab975be46c375d789"
LOCK = "06db1262d262b8a21eb47db4d7f7c041564812e9"
DRIVER = "3f9d9680e41962fd409e308eabe8abb9814275dbd5bf27250e880b528f3f90af"
TARGET = "8f32690359b9af46af24ad850a4a19d786923fe2237b9e8fb5a7e36db631f03c"
OFFICIAL = ROOT / "official-test-evaluation"

def verify(path, digest):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"Checksum mismatch: {path}")

class Images(Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.transform = build_transforms(224, is_train=False)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))

def stage_images(ids, folder):
    audit = json.loads((REPO / "experiments/cfed/prelock/audit/content_overlap_summary.json").read_text())
    archive = folder / "test.zip"
    if not archive.exists():
        local = sorted(scorer.MANIFEST.parent.rglob("*.zip"))
        partial = archive.with_suffix(".partial")
        for candidate in local:
            with candidate.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == audit["test_archive_sha256"]:
                    shutil.copyfile(candidate, partial)
                    break
        else:
            subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(partial), audit["test_archive_url"]], check=True)
        verify(partial, audit["test_archive_sha256"])
        partial.replace(archive)
    verify(archive, audit["test_archive_sha256"])
    with zipfile.ZipFile(archive) as z:
        members = [n for n in z.namelist() if Path(n).suffix.lower() in (".jpg", ".jpeg") and Path(n).stem in ids]
        by_id = {Path(n).stem: n for n in members}
        if len(members) != len(ids) or set(by_id) != set(ids):
            raise ValueError("Official ZIP and manifest image IDs differ.")
        paths = []
        for image_id in sorted(ids):
            dest = folder / (image_id + ".jpg")
            dest.write_bytes(z.read(by_id[image_id]))
            paths.append(dest)
    return paths

def infer(row, loader):
    path = ROOT / row.checkpoint
    with tempfile.TemporaryDirectory(dir="/content") as tmp:
        local = Path(tmp) / "weights.pt"
        shutil.copyfile(path, local)
        verify(local, row.sha256)
        state = torch.load(local, map_location="cpu", weights_only=True)
    recipe = state["recipe"]
    arch = MOBILENET if row.arm in ("CM", "C1") else CONVNEXT
    if (recipe["backbone"], recipe["classes"], recipe["seed"], state["epoch"]) != (
        arch, scorer.CLASSES, row.seed, row.expected_epochs
    ):
        raise ValueError(f"Checkpoint recipe mismatch: {row.name}")
    model = timm.create_model(arch, pretrained=False, num_classes=7, drop_rate=0.2)
    model.load_state_dict(state["model"], strict=True)
    del state
    model = model.eval().float().cuda()
    with torch.inference_mode():
        return np.concatenate([model(batch.cuda(non_blocking=True)).float().cpu().numpy() for batch in loader])

def show_result():
    result = pd.read_csv(OFFICIAL / "paired_intervals.csv")
    print(result.query("quantity == 'BA_pp'").to_string(index=False), flush=True)
    print("[RESULTS]", OFFICIAL, flush=True)

def main():
    _, protocol_sha = scorer.read_lock(REPO)
    print("[LOCK VERIFIED]", protocol_sha, flush=True)
    if (OFFICIAL / "completed.json").exists():
        done = json.loads((OFFICIAL / "completed.json").read_text())
        if done["protocol_sha256"] != protocol_sha:
            raise ValueError("An evaluation under a different protocol is already recorded.")
        show_result()
        return
    if (OFFICIAL / "unblinding.json").exists():
        raise RuntimeError("An earlier scoring attempt opened the ledger. Preserve it and inspect its status.")
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime.")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    verify(scorer.MANIFEST, scorer.TEST_SHA)
    ids = sorted(pd.read_csv(scorer.MANIFEST, usecols=["image_id"]).image_id)
    if len(ids) != len(set(ids)) or len(ids) != 1512:
        raise ValueError("Invalid official image IDs.")
    inv = ROOT / "checkpoint-audits/20261215T135324726370Z/checkpoint_inventory.csv"
    verify(inv, INV)
    records = pd.read_csv(inv)
    if len(records) != 60 or not records.status.eq("PASS").all():
        raise ValueError("Checkpoint inventory is incomplete.")
    caldir = ROOT / "targets" / LOCK / DRIVER / "20261214T083806551750Z"
    verify(caldir / "targets.npz", TARGET)
    cal = json.loads((caldir / "calibration.json").read_text())
    temp = float(cal["global_temperature"])
    if cal["targets_sha256"] != TARGET or round(temp, 6) != 2.103115:
        raise ValueError("Development temperature does not match the completed target run.")
    local = Path("/content/cfed-official-images")
    local.mkdir(exist_ok=True)
    paths = stage_images(set(ids), local)
    loader = DataLoader(Images(paths), batch_size=32, shuffle=False, num_workers=2, pin_memory=True,
                        persistent_workers=True)
    env = dict(protocol=protocol_sha, inventory=INV, exporter=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               torch=str(torch.__version__), timm=timm.__version__, gpu=torch.cuda.get_device_name(0),
               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), batch=32, precision="fp32")
    tag = hashlib.sha256(json.dumps(env,sort_keys=True).encode()).hexdigest()[:16]
    out = ROOT / "official-score-exports" / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "environment.json").write_text(json.dumps(env,indent=2))
    frames, teacher_logp = [], []
    def append_frame(arm, seed, scores):
        frame = pd.DataFrame(scores, columns=scorer.SCORES)
        frame.insert(0, "seed", seed)
        frame.insert(0, "arm", arm)
        frame.insert(0, "image_id", ids)
        frames.append(frame)
    for i,row in enumerate(records.itertuples(index=False),1):
        path = out / (row.name + ".npz")
        if not path.is_file():
            scores = infer(row, loader)
            if scores.shape != (1512,7) or not np.isfinite(scores).all():
                raise ValueError(f"Invalid scores: {row.name}")
            with tempfile.NamedTemporaryFile(dir=out, suffix=".npz", delete=False) as f:
                np.savez_compressed(f, scores=scores, ids=np.asarray(ids), checkpoint=row.sha256)
            os.replace(f.name, path)
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ids"], ids)
            scores = z["scores"]
            if z["checkpoint"].item() != row.sha256 or scores.shape != (1512,7) or not np.isfinite(scores).all():
                raise ValueError(f"Invalid saved export: {path}")
        if row.role == "teacher":
            teacher_logp.append(log_softmax(scores.astype(np.float64),axis=1))
        else:
            append_frame(row.arm, row.seed, scores)
        print(f"[EXPORT] {i}/60 | {row.name}", flush=True)
    assert len(teacher_logp)==10 and len(frames)==50
    append_frame("E",-1,logsumexp(np.stack(teacher_logp),axis=0)-np.log(10))
    pred = pd.concat(frames,ignore_index=True)
    assert len(pred)==77112 and not pred.duplicated(["image_id","arm","seed"]).any()
    output = out / "predictions.csv"
    temp_file = output.with_suffix(".tmp")
    pred.to_csv(temp_file,index=False,float_format="%.17g")
    temp_file.replace(output)
    print("[EXPORT COMPLETE]", len(pred), output, flush=True)
    scorer.run(REPO, ROOT, scorer.MANIFEST, output, temp)
    show_result()

if __name__ == "__main__":
    main()
