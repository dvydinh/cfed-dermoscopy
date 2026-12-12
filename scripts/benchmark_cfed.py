"""FP32 inference benchmark adapted from the original measurement notebook."""
from pathlib import Path
import argparse
import csv
import gc
import hashlib
import json
import platform
import time
import numpy as np
import torch
from torch import nn
import timm
from cfed_targets import STUDY

parser = argparse.ArgumentParser(description="Benchmark the original CFED checkpoints on one device.")
parser.add_argument("--weights", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
args = parser.parse_args()
if args.output.resolve().is_relative_to(STUDY):
    parser.error("Select a separate directory for replication")
if args.device == "cpu":
    torch.set_num_threads(4)
device = torch.device(args.device)
cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")), platform.machine())
if device.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
torch.manual_seed(2026)
root = args.weights
inventory = STUDY / "development-report/checkpoint_inventory.csv"
with inventory.open() as stream:
    records = {row["name"]: row for row in csv.DictReader(stream)}
assert len(records) == 60 and all(row["status"] == "PASS" for row in records.values())
config = dict(device=device.type, hardware=torch.cuda.get_device_name() if device.type == "cuda" else cpu,
              cpu=cpu, threads=torch.get_num_threads(), torch=str(torch.__version__), timm=timm.__version__,
              cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), precision="float32",
              latency_warmup=50, latency_iterations=200, throughput_warmup=2, throughput_iterations=5,
              inventory_sha256=hashlib.sha256(inventory.read_bytes()).hexdigest(),
              version=1, input_size=224, seed=0)
tag = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
out = args.output / f"{device.type}-{tag}"
out.mkdir(parents=True, exist_ok=True)
print("[DEVICE]", config["hardware"], "|", device, "| CPU threads", config["threads"], flush=True)
print("[OUTPUT]", out, flush=True)

def load_model(name):
    row = records[name]
    path = root / row["checkpoint"]
    if not path.is_file():
        matches = list(root.rglob(name + ".pt"))
        if len(matches) != 1:
            raise ValueError(f"Expected one archived {name}.pt in {root}")
        path = matches[0]
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            raise ValueError(f"Checkpoint digest mismatch for {name}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = timm.create_model(state["recipe"]["backbone"], pretrained=False, num_classes=7, drop_rate=0.2)
    model.load_state_dict(state["model"], strict=True)
    return model.eval().float().to(device)

class Ensemble(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.members = nn.ModuleList(models)
    def forward(self, x):
        probs = torch.stack([model(x).softmax(-1) for model in self.members]).mean(0)
        return probs.log()

def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()

@torch.inference_mode()
def measure(model):
    x = torch.randn(1, 3, 224, 224, device=device)
    macs = 0
    def count(module, args, output):
        nonlocal macs
        width = (module.weight[0].numel() if isinstance(module, nn.Conv2d) else module.in_features)
        macs += output.numel() * width
    handles = [m.register_forward_hook(count) for m in model.modules() if isinstance(m, (nn.Linear, nn.Conv2d))]
    try:
        y = model(x)
        assert y.shape == (1, 7) and torch.isfinite(y).all()
    finally:
        for h in handles:
            h.remove()
    for _ in range(config["latency_warmup"]):
        model(x)
    sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ms = []
    for _ in range(config["latency_iterations"]):
        start = time.perf_counter()
        model(x)
        sync()
        ms.append(1000 * (time.perf_counter() - start))
    peak1 = torch.cuda.max_memory_allocated() if device.type == "cuda" else None
    del x, y
    batch = torch.randn(64, 3, 224, 224, device=device)
    for _ in range(config["throughput_warmup"]):
        model(batch)
    sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(config["throughput_iterations"]):
        model(batch)
    sync()
    seconds = time.perf_counter() - start
    peak64 = torch.cuda.max_memory_allocated() if device.type == "cuda" else None
    return dict(parameters=sum(p.numel() for p in model.parameters()), conv_linear_flops=2*macs,
                latency_ms=ms, median_ms=float(np.median(ms)), q1_ms=float(np.percentile(ms,25)),
                q3_ms=float(np.percentile(ms,75)), images_per_second=64*config["throughput_iterations"]/seconds,
                peak_allocated_bytes_batch1=peak1, peak_allocated_bytes_batch64=peak64)

import pandas as pd
rows = []
for arm in ("B1", "M", "C1", "CM", "E"):
    path = out / f"{arm}.json"
    if path.exists():
        result = json.loads(path.read_text())
        assert result["config"] == config and result["arm"] == arm and len(result["latency_ms"]) == 200
    else:
        print("[MEASURE]", arm, flush=True)
        names = [f"teacher_r{r}_f{f}" for r in range(2) for f in range(5)] if arm == "E" else [f"{arm}_s0"]
        model = Ensemble([load_model(n) for n in names]).eval() if arm == "E" else load_model(names[0])
        result = dict(arm=arm, config=config, checkpoints=names, **measure(model))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
        tmp.replace(path)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    rows.append({k:v for k,v in result.items() if k not in ("latency_ms","config","checkpoints")})
    print("[READY]", arm, flush=True)
table = pd.DataFrame(rows)
table.to_csv(out / "efficiency.csv", index=False)
print(table.to_string(index=False))
print("[SAVED]", out / "efficiency.csv")
