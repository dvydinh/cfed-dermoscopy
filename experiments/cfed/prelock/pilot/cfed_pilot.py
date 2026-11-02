"""CFED development-only pilot (plan sections 4, 6 and 8.4)."""

import hashlib
import json
import math
from pathlib import Path
import random
import shutil

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
import timm
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from torchvision import transforms

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)

IMAGENET_STD = (0.229, 0.224, 0.225)

def build_transforms(img_size: int = 224, is_train: bool = True) -> transforms.Compose:
    """Build torchvision image transforms for training or evaluation."""
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=20),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

EPOCHS = 20
BATCH = 32
CONVNEXT = "convnext_tiny.in12k_ft_in1k"
MOBILENET = "mobilenetv3_large_100.ra_in1k"
EXPECTED_FOLDS_SHA = "248fae495d7857a275bec64a6536bfae607f60add68c654e74e5c31e25200a13"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


class Images(Dataset):
    def __init__(self, frame, index, training=False, target=None):
        self.paths = [index[key] for key in frame.image_id]
        self.labels = torch.tensor(frame.label.to_numpy(), dtype=torch.long)
        self.transform = build_transforms(224, is_train=training)
        self.target = self.labels if target is None else torch.as_tensor(target, dtype=torch.float32)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as file:
            image = self.transform(file.convert("RGB"))
        return image, self.target[index]


def prior(frame):
    counts = np.bincount(frame.label, minlength=len(CLASS_NAMES))
    if np.any(counts == 0):
        raise ValueError("All seven classes must be represented in every training partition.")
    return counts / counts.sum()


def mean_class(values, labels):
    return float(np.mean([values[labels == k].mean() for k in range(len(CLASS_NAMES))]))


def evidence_views(images):
    for flipped in (images, images.flip(-1)):
        for turns in range(4):
            yield torch.rot90(flipped, turns, (-2, -1)).contiguous()


class Pilot:
    def __init__(self, folds_path, image_root, output, workers=2):
        if not torch.cuda.is_available():
            raise RuntimeError("Select a GPU runtime before starting the pilot.")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.workers = workers
        self.precision = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.folds_sha = file_sha(Path(folds_path))
        if self.folds_sha != EXPECTED_FOLDS_SHA:
            raise ValueError("folds.csv does not match the prepared development manifest.")
        frame = pd.read_csv(folds_path).sort_values("image_id").reset_index(drop=True)
        frame["label"] = frame.dx.map({name: i for i, name in enumerate(CLASS_NAMES)}).astype(int)
        self.dev = frame[frame.fold_r0 != 4].reset_index(drop=True)
        self.hold = frame[frame.fold_r0 == 4].reset_index(drop=True)
        if set(self.dev.lesion_id) & set(self.hold.lesion_id):
            raise ValueError("A lesion crosses the pilot hold-out boundary.")
        if frame.groupby("lesion_id").fold_r0.nunique().max() != 1:
            raise ValueError("A lesion crosses tuning teacher folds.")
        self.index = {}
        expected = set(frame.image_id)
        for path in Path(image_root).rglob("*"):
            if path.suffix.lower() in (".jpg", ".jpeg", ".png") and path.stem in expected:
                if path.stem in self.index:
                    raise ValueError(f"Duplicate image ID under image directory: {path.stem}")
                self.index[path.stem] = path
        missing = expected - self.index.keys()
        if missing:
            raise FileNotFoundError(f"{len(missing)} manifest images missing: {sorted(missing)[:5]}")
        self.environment = {
            "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "timm": timm.__version__, "amp": str(self.precision),
            "folds_sha256": self.folds_sha, "classes": CLASS_NAMES, "batch": BATCH, "epochs": EPOCHS,
            "weight_decay": 0.01, "drop_rate": 0.2, "warmup_epochs": 2, "image_size": 224,
            "selection": "final epoch", "pilot_holdout_fold": 4,
            "source_sha256": file_sha(Path(__file__)), "workers": workers,
        }
        print(f"[GPU] {self.environment['gpu']} | {self.precision} | batch={BATCH}")
        print(f"[PILOT] {len(self.dev):,} development images | {len(self.hold):,} hold-out images")
        print(f"[DRIVE] {self.output}", flush=True)
        environment_path = self.output / "environment.json"
        if environment_path.exists() and json.loads(environment_path.read_text()) != self.environment:
            raise ValueError("Saved environment differs. Use the same environment or a new RUN_ID.")
        if not environment_path.exists():
            write_json(environment_path, self.environment)

    def stage_images(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for number, (image_id, source) in enumerate(self.index.items(), 1):
            destination = folder / source.name
            if not destination.exists() or destination.stat().st_size != source.stat().st_size:
                temporary = destination.with_suffix(".partial")
                shutil.copyfile(source, temporary)
                temporary.replace(destination)
            self.index[image_id] = destination
            if number % 2000 == 0 or number == len(self.index):
                print(f"[LOCAL] {number:,}/{len(self.index):,} images", flush=True)

    def loader(self, frame, training=False, target=None, seed=0):
        return DataLoader(
            Images(frame, self.index, training, target), batch_size=BATCH,
            shuffle=training, generator=torch.Generator().manual_seed(seed),
            num_workers=self.workers, pin_memory=True,
        )

    def fit(self, name, frame, backbone, seed, learning_rate, targets=None):
        path = self.output / (name + ".pt")
        last = None
        if path.is_file():
            last = torch.load(path, map_location="cpu", weights_only=True)
        fingerprint = {
            **self.environment, "seed": seed, "learning_rate": learning_rate, "backbone": backbone,
            "images": hashlib.sha256("\n".join(frame.image_id).encode()).hexdigest(),
            "targets": None if targets is None else hashlib.sha256(targets.tobytes()).hexdigest(),
        }
        if last is not None and last["recipe"] != fingerprint:
            raise ValueError(f"Saved recipe differs for {name}. Use a new RUN_ID for a different setup.")
        seed_everything(seed)
        model = timm.create_model(
            backbone, pretrained=last is None, num_classes=len(CLASS_NAMES), drop_rate=0.2
        ).to("cuda")
        print(f"[MODEL] {name} | {backbone} | {sum(p.numel() for p in model.parameters()):,} parameters")
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=self.precision == torch.float16)
        start = 0
        history = []
        if last is not None:
            model.load_state_dict(last["model"])
            start = last["epoch"]
            history = last["history"]
            if start < EPOCHS:
                optimizer.load_state_dict(last["optimizer"])
                scaler.load_state_dict(last["scaler"])
            print(f"[RESUME] {name} | {start}/{EPOCHS} completed epochs", flush=True)
            del last
        log_prior = torch.tensor(np.log(prior(frame)), device="cuda", dtype=torch.float32)
        for epoch in range(start, EPOCHS):
            epoch_seed = 10_000 * seed + epoch
            seed_everything(epoch_seed)
            model.train()
            loader = self.loader(frame, training=True, target=targets, seed=epoch_seed)
            summed_loss = 0.0
            for index, (images, target) in enumerate(loader):
                progress = epoch + index / len(loader)
                if progress < 2:
                    factor = (progress + 1 / len(loader)) / 2
                else:
                    progress = (epoch * len(loader) + index - 2 * len(loader)) / (18 * len(loader) - 1)
                    factor = 0.5 * (1 + math.cos(math.pi * progress))
                optimizer.param_groups[0]["lr"] = learning_rate * factor
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=self.precision):
                    logits = model(images.to("cuda", non_blocking=True))
                adjusted = logits.float() + log_prior
                loss = F.cross_entropy(adjusted, target.to("cuda", non_blocking=True))
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                summed_loss += loss.detach().item() * len(images)
                if index == 0:
                    print(f"[TRAIN] {name} | epoch {epoch + 1:02d}/{EPOCHS} | first batch", flush=True)
            value = summed_loss / len(frame)
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite training loss for {name}, epoch {epoch + 1}.")
            history.append(value)
            state = {"model": model.state_dict(), "recipe": fingerprint, "epoch": epoch + 1, "history": history}
            if epoch + 1 < EPOCHS:
                state.update(optimizer=optimizer.state_dict(), scaler=scaler.state_dict())
            temporary = path.with_suffix(".pt.tmp")
            torch.save(state, temporary)
            temporary.replace(path)
            print(f"[EPOCH] {name} | {epoch + 1:02d}/{EPOCHS} | loss={value:.5f}", flush=True)
        return model

    @torch.inference_mode()
    def predict(self, model, frame, eight_views=False):
        chunks = []
        model.eval()
        for images, _ in self.loader(frame):
            images = images.to("cuda", non_blocking=True)
            if eight_views:
                probabilities = [model(view).float().softmax(-1) for view in evidence_views(images)]
                result = torch.stack(probabilities).mean(0)
            else:
                result = model(images).float()
            chunks.append(result.cpu().numpy())
        output = np.concatenate(chunks)
        if not np.isfinite(output).all():
            raise FloatingPointError("Non-finite inference output.")
        return output

    def train_teachers(self):
        for fold in range(4):
            name = f"tuning_teacher_fold{fold}"
            train = self.dev[self.dev.fold_r0 != fold]
            model = self.fit(name, train, CONVNEXT, fold, 1e-4)
            cache = self.output / (name + "_views.npz")
            checkpoint_sha = file_sha(self.output / (name + ".pt"))
            if cache.exists():
                with np.load(cache) as saved:
                    if saved["checkpoint_sha"].item() == checkpoint_sha and np.array_equal(
                        saved["image_ids"], self.dev.image_id.to_numpy(dtype=str)
                    ):
                        print(f"[REUSE] {cache.name}", flush=True)
                        del model
                        continue
            probabilities = self.predict(model, self.dev, eight_views=True)
            temporary = cache.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, probabilities=probabilities,
                                image_ids=self.dev.image_id.to_numpy(dtype=str), checkpoint_sha=checkpoint_sha)
            temporary.replace(cache)
            del model
            print(f"[SAVED] {cache.name}", flush=True)

    def diagnose_targets(self):
        pooled = []
        for fold in range(4):
            name = f"tuning_teacher_fold{fold}"
            with np.load(self.output / (name + "_views.npz")) as cache:
                if (not np.array_equal(cache["image_ids"], self.dev.image_id.to_numpy(dtype=str))
                        or cache["checkpoint_sha"].item() != file_sha(self.output / (name + ".pt"))):
                    raise ValueError(f"Teacher export provenance mismatch for {name}.")
                pooled.append(cache["probabilities"].astype(np.float64))
        pooled = np.stack(pooled)
        fold_ids = self.dev.fold_r0.to_numpy()
        rows = np.arange(len(self.dev))
        labels = self.dev.label.to_numpy()
        honest_scores = np.log(np.maximum(pooled[fold_ids, rows], 1e-300))
        in_scores = np.log(np.maximum((pooled.sum(0) - pooled[fold_ids, rows]) / 3, 1e-300))
        self.posterior = np.empty_like(honest_scores)
        in_posterior = np.empty_like(honest_scores)
        temperatures = []
        log_prior = np.log(prior(self.dev))
        for fold in range(4):
            keep = fold_ids != fold
            scores = honest_scores[keep]
            fit = minimize_scalar(
                lambda log_t: -log_softmax(scores / np.exp(log_t) + log_prior, axis=1)
                [np.arange(keep.sum()), labels[keep]].mean(),
                bounds=(math.log(0.05), math.log(20.0)), method="bounded",
            )
            if not fit.success:
                raise RuntimeError(f"Temperature optimization failed for fold {fold}.")
            t = math.exp(fit.x)
            self.posterior[~keep] = softmax(honest_scores[~keep] / t + log_prior, axis=1)
            in_posterior[~keep] = softmax(in_scores[~keep] / t + log_prior, axis=1)
            temperatures.append({"fold": fold, "temperature": t, "prior": np.exp(log_prior).tolist()})
        write_json(self.output / "temperatures.json", temperatures)
        detail = []
        for label, probabilities in [("held_out_1_teacher", self.posterior), ("in_sample_3_teachers", in_posterior)]:
            p_true = probabilities[rows, labels]
            entropy = -(probabilities * np.log(np.maximum(probabilities, 1e-300))).sum(1)
            correct = probabilities.argmax(1) == labels
            for k, name in enumerate(CLASS_NAMES):
                mask = labels == k
                detail.append(dict(target=label, dx=name, images=int(mask.sum()),
                                   mean_p_true=float(p_true[mask].mean()), entropy=float(entropy[mask].mean()),
                                   accuracy=float(correct[mask].mean())))
        report = pd.DataFrame(detail)
        report.to_csv(self.output / "D1.csv", index=False)
        predictions = self.dev[["image_id", "lesion_id", "dx", "fold_r0"]].copy()
        for k, name in enumerate(CLASS_NAMES):
            predictions[f"honest_{name}"] = self.posterior[:, k]
            predictions[f"in_sample_{name}"] = in_posterior[:, k]
        predictions.to_csv(self.output / "pilot_teacher_targets.csv", index=False)
        print(report.to_string(index=False), flush=True)

    def score_student(self, name, backbone, seed, rate, anchor):
        target = None
        if anchor:
            one_hot = np.eye(len(CLASS_NAMES))[self.dev.label.to_numpy()]
            target = ((1 - anchor) * one_hot + anchor * self.posterior).astype(np.float32)
        model = self.fit(name, self.dev, backbone, seed, rate, target)
        logits = self.predict(model, self.hold)
        del model
        labels = self.hold.label.to_numpy()
        nll = -log_softmax(logits.astype(np.float64), axis=1)[np.arange(len(labels)), labels]
        record = {
            "run": name, "seed": seed, "learning_rate": rate, "lambda": anchor,
            "balanced_accuracy": mean_class(logits.argmax(1) == labels, labels),
            "balanced_nll": mean_class(nll, labels),
        }
        out = self.hold[["image_id", "lesion_id", "dx"]].copy()
        out[list(CLASS_NAMES)] = logits
        out.to_csv(self.output / f"{name}_holdout_logits.csv", index=False)
        write_json(self.output / f"{name}_metrics.json", record)
        print(f"[PILOT SCORE] {record}", flush=True)
        return record

    def run_students(self):
        if not hasattr(self, "posterior"):
            self.diagnose_targets()
        table = []
        for arm, anchor in [("B1", 0.0), ("M_l05", 0.5), ("M_l09", 0.9)]:
            for seed in range(2):
                table.append(self.score_student(f"{arm}_s{seed}", CONVNEXT, seed, 1e-4, anchor))
        means = pd.DataFrame(table).groupby("lambda")[["balanced_accuracy", "balanced_nll"]].mean()
        anchor = max((0.5, 0.9), key=lambda value: means.loc[value, "balanced_accuracy"])
        rates = (1e-4, 3e-4, 1e-3)
        tuning = [self.score_student(f"C1_lr{rate:g}_s0", MOBILENET, 0, rate, 0.0) for rate in rates]
        best = max(tuning, key=lambda row: row["balanced_accuracy"])
        rate = best["learning_rate"]
        c1 = [best, self.score_student(f"C1_lr{rate:g}_s1", MOBILENET, 1, rate, 0.0)]
        cm = [self.score_student(f"CM_l{anchor:g}_lr{rate:g}_s{seed}", MOBILENET, seed, rate, anchor)
              for seed in range(2)]
        gain_conv = 100 * (means.loc[anchor, "balanced_accuracy"] - means.loc[0.0, "balanced_accuracy"])
        nll_conv = means.loc[anchor, "balanced_nll"] - means.loc[0.0, "balanced_nll"]
        gain_mobile = 100 * float(np.mean([m["balanced_accuracy"] - b["balanced_accuracy"]
                                          for m, b in zip(cm, c1, strict=True)]))
        g1a = bool(gain_conv >= 1.0 and nll_conv < 0)
        g1b = bool(gain_mobile >= 2.0)
        primary = "M vs B1" if g1a else ("CM vs C1" if g1b else None)
        gate = {"lambda": anchor, "compact_lr": rate, "convnext_delta_BA_pp": float(gain_conv),
                "convnext_delta_balanced_NLL": float(nll_conv), "compact_delta_BA_pp": gain_mobile,
                "G1a": g1a, "G1b": g1b, "proposed_primary": primary}
        pd.DataFrame(table + tuning + [c1[1]] + cm).to_csv(self.output / "pilot_scores.csv", index=False)
        write_json(self.output / "pilot_gate.json", gate)
        print(f"[G1] {json.dumps(gate)}", flush=True)
