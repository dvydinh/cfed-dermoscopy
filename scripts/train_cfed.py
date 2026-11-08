"""Train CFED from HAM development images, independently of the official evaluation."""
import argparse
import fcntl
import hashlib
import math
from pathlib import Path
import sys
import time

import numpy as np
import timm
import torch
from torch.nn import functional as F

from cfed_targets import CLASSES, STUDY, build_targets, development, receipts

sys.path.insert(0, str(STUDY / "prelock/pilot"))
import cfed_pilot as base


def training_loss(arm, logits, target, log_prior):
    if arm == "B0":
        return F.cross_entropy(logits, target)
    adjusted = logits + log_prior
    if arm == "B2":
        hard = F.cross_entropy(adjusted, target[:, 0].long())
        student_log_p = F.log_softmax(logits / 4.0, dim=1)
        kd = F.kl_div(student_log_p, target[:, 1:], reduction="batchmean")
        return 0.1 * hard + 0.9 * (4.0 ** 2) * kd
    return F.cross_entropy(adjusted, target)


class Trainer(base.Pilot):
    """Reuse the locked dataset, augmentation, sampler and training schedule."""
    def __init__(self, images, out, dev, runs):
        self.output = out
        self.runs = runs
        self.workers = 2
        self.precision = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.index = {}
        needed = set(dev.image_id)
        for path in images.rglob("*"):
            if path.suffix.lower() in {".jpeg", ".jpg", ".png"} and path.stem in needed:
                if path.stem in self.index:
                    raise ValueError(f"Duplicate HAM image: {path.stem}")
                self.index[path.stem] = path
        if needed != self.index.keys():
            raise ValueError(f"Missing {len(needed - self.index.keys())} HAM images")
        self.environment = dict(classes=CLASSES, torch=str(torch.__version__), timm=timm.__version__,
                                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                                precision=str(self.precision), workers=self.workers, batch=base.BATCH,
                                trainer_sha256=base.file_sha(Path(__file__)),
                                base_sha256=base.file_sha(Path(base.__file__)))

    def fit(self, name, frame, targets):
        record = self.runs[name]
        recipe = record["recipe"]
        backbone = recipe["backbone"]
        seed = recipe["seed"]
        epochs = recipe["epochs"]
        learning_rate = recipe["learning_rate"]
        arm = name.rsplit("_s", 1)[0]
        path = self.output / (name + ".pt")
        last = None
        if path.is_file():
            last = torch.load(path, map_location="cpu", weights_only=True)
        fingerprint = {
            **self.environment, "name": name, "epochs": epochs, "seed": seed, "learning_rate": learning_rate, "backbone": backbone,
            "images": hashlib.sha256("\n".join(frame.image_id).encode()).hexdigest(),
            "targets": None if targets is None else hashlib.sha256(targets.tobytes()).hexdigest(),
        }
        if fingerprint["images"] != recipe["images"]:
            raise ValueError(f"Development IDs differ for {name}")
        if last is not None and last["recipe"] != fingerprint:
            raise ValueError(f"Saved recipe differs for {name}. Use a new RUN_ID for a different setup.")
        base.seed_everything(seed)
        model = timm.create_model(
            backbone, pretrained=last is None, num_classes=len(CLASSES), drop_rate=0.2
        ).to("cuda")
        print(f"[MODEL] {name} | {backbone} | {sum(p.numel() for p in model.parameters()):,} parameters")
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=self.precision == torch.float16)
        start = 0
        history = []
        epoch_seconds = []
        if last is not None:
            model.load_state_dict(last["model"])
            start = last["epoch"]
            history = last["history"]
            epoch_seconds = last["epoch_seconds"]
            if not (len(epoch_seconds) == len(history) == start and 0 <= start <= epochs):
                raise ValueError(f"Invalid checkpoint history for {name}")
            if start < epochs:
                optimizer.load_state_dict(last["optimizer"])
                scaler.load_state_dict(last["scaler"])
            print(f"[RESUME] {name} | {start}/{epochs} completed epochs", flush=True)
            del last
        log_prior = torch.tensor(np.log(base.prior(frame)), device="cuda", dtype=torch.float32)
        for epoch in range(start, epochs):
            torch.cuda.synchronize()
            began = time.perf_counter()
            epoch_seed = 10_000 * seed + epoch
            base.seed_everything(epoch_seed)
            model.train()
            loader = self.loader(frame, training=True, target=targets, seed=epoch_seed)
            summed_loss = 0.0
            for index, (images, target) in enumerate(loader):
                progress = epoch + index / len(loader)
                if progress < 2:
                    factor = (progress + 1 / len(loader)) / 2
                else:
                    progress = (epoch * len(loader) + index - 2 * len(loader)) / ((epochs - 2) * len(loader) - 1)
                    factor = 0.5 * (1 + math.cos(math.pi * progress))
                optimizer.param_groups[0]["lr"] = learning_rate * factor
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=self.precision):
                    logits = model(images.to("cuda", non_blocking=True))
                loss = training_loss(arm, logits.float(), target.to("cuda", non_blocking=True), log_prior)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                summed_loss += loss.detach().item() * len(images)
                if index == 0:
                    print(f"[TRAIN] {name} | epoch {epoch + 1:02d}/{epochs} | first batch", flush=True)
            value = summed_loss / len(frame)
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite training loss for {name}, epoch {epoch + 1}.")
            torch.cuda.synchronize()
            epoch_seconds.append(time.perf_counter() - began)
            history.append(value)
            state = {"model": model.state_dict(), "recipe": fingerprint, "epoch": epoch + 1, "history": history,
                     "epoch_seconds": epoch_seconds, "train_lesions": sorted(frame.lesion_id.unique().tolist())}
            if epoch + 1 < epochs:
                state.update(optimizer=optimizer.state_dict(), scaler=scaler.state_dict())
            temporary = path.with_suffix(".pt.tmp")
            torch.save(state, temporary)
            temporary.replace(path)
            print(f"[EPOCH] {name} | {epoch + 1:02d}/{epochs} | loss={value:.5f} | {epoch_seconds[-1]:.1f}s", flush=True)
        base.write_json(path.with_suffix(".json"), {
            "name": name, "recipe": fingerprint, "checkpoint_sha256": base.file_sha(path),
            "epoch_seconds_total": sum(epoch_seconds), "final_loss": history[-1],
        })
        return model


@torch.inference_mode()
def export_evidence(model, trainer, dev, path, ck_sha):
    ids = dev.image_id.to_numpy(dtype=str)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["checkpoint_sha"].item() != ck_sha or not np.array_equal(saved["image_ids"], ids):
                raise ValueError(f"Prediction provenance mismatch: {path}")
        return
    model.eval()
    scores, pooled = [], []
    for images, _ in trainer.loader(dev):
        views = iter(base.evidence_views(images.to("cuda", non_blocking=True)))
        identity = model(next(views)).float()
        total = identity.softmax(-1)
        for v in views:
            total += model(v).float().softmax(-1)
        scores.append(identity.cpu().numpy())
        pooled.append((total / 8).cpu().numpy())
    scores, pooled = np.concatenate(scores), np.concatenate(pooled)
    if (scores.shape != (len(ids), len(CLASSES)) or pooled.shape != scores.shape
            or not np.isfinite(scores).all() or not np.isfinite(pooled).all()):
        raise ValueError("Invalid teacher evidence")
    np.testing.assert_allclose(pooled.sum(1), 1, atol=1e-5)
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, image_ids=ids, identity_logits=scores,
                        mean_view_probabilities=pooled, checkpoint_sha=ck_sha)
    temporary.replace(path)


def main():
    runs = receipts()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path, help="Extracted HAM development images")
    parser.add_argument("--output", required=True, type=Path, help="Directory for a new or resumed run")
    parser.add_argument("--runs", required=True, nargs="+", choices=[*runs, "teachers", "students", "all"])
    parser.add_argument("--fresh-teachers", action="store_true",
                        help="Use exports generated in this output directory instead of archived teacher scores")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Training requires CUDA. Use replay_cfed.py for CPU verification.")
    if args.output.resolve().is_relative_to(STUDY.resolve()):
        parser.error("Choose a working directory outside experiments/cfed")
    args.output.mkdir(parents=True, exist_ok=True)
    dev = development()
    teachers = sorted(name for name in runs if name.startswith("teacher_"))
    students = sorted(set(runs) - set(teachers))
    groups = {"all": teachers + students, "teachers": teachers, "students": students}
    selected = list(dict.fromkeys(name for key in args.runs for name in groups.get(key, [key])))
    fresh = args.fresh_teachers or "all" in args.runs
    if set(teachers).intersection(selected) and set(students).intersection(selected) and not fresh:
        parser.error("Select --fresh-teachers for a mixed teacher/student queue")
    with (args.output / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trainer = Trainer(args.images, args.output, dev, runs)
        print(f"Device: {trainer.environment['gpu']} | Batch: {base.BATCH} | Output: {args.output}", flush=True)
        for name in teachers:
            if name not in selected:
                continue
            rec = runs[name]
            held = dev[f"fold_r{rec['repeat']}"].eq(rec["fold"])
            train = dev.loc[~held].reset_index(drop=True)
            model = trainer.fit(name, train, None)
            checkpoint = args.output / f"{name}.pt"
            export_evidence(model, trainer, dev, args.output / f"{name}.npz", base.file_sha(checkpoint))
            del model
        if not set(students).intersection(selected):
            return
        directory = STUDY / "evidence"
        if fresh:
            directory = args.output
            for name in teachers:
                ck = directory / f"{name}.pt"
                state = torch.load(ck, map_location="cpu", weights_only=True)
                rec = runs[name]
                if (state["epoch"] != 20 or state["recipe"]["name"] != name
                        or state["recipe"]["images"] != rec["recipe"]["images"]
                        or set(state["train_lesions"]) != set(dev.loc[
                            dev[f"fold_r{rec['repeat']}"] != rec["fold"], "lesion_id"])):
                    raise ValueError(f"Invalid fresh teacher: {name}")
                del state
                rec["checkpoint_sha256"] = base.file_sha(ck)
                rec["predictions_sha256"] = base.file_sha(directory / f"{name}.npz")
        targets, _, temperature = build_targets(dev, directory, runs)
        print(f"Development temperature: {temperature:.8f}", flush=True)
        for name in selected:
            if name not in students:
                continue
            arm = name.rsplit("_s", 1)[0]
            target = targets.get(arm)
            if not fresh and target is not None and hashlib.sha256(target.tobytes()).hexdigest() != runs[name]["recipe"]["targets"]:
                raise ValueError(f"Reconstructed target hash mismatch for {name}")
            if (target is None) != (runs[name]["recipe"]["targets"] is None):
                raise ValueError(f"Missing or unexpected target for {name}")
            model = trainer.fit(name, dev, target)
            del model


if __name__ == "__main__":
    main()
