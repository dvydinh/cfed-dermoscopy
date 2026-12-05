"""Export raw seven-class student scores for a separate directory of research images."""
import argparse
from pathlib import Path
import sys

import pandas as pd
import timm
import torch
from PIL import Image

from cfed_targets import CLASSES, STUDY

sys.path.insert(0, str(STUDY / "prelock/pilot"))
from cfed_pilot import build_transforms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Verified or locally trained student")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(STUDY):
        parser.error("Choose a new CSV outside experiments/cfed")
    paths = sorted(p for p in args.images.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        parser.error("No input images found")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    recipe = state["recipe"]
    if recipe["classes"] != CLASSES or state["epoch"] != recipe["epochs"]:
        parser.error("Expected a complete seven-class checkpoint")
    model = timm.create_model(recipe["backbone"], pretrained=False, num_classes=7, drop_rate=0.2)
    model.load_state_dict(state["model"], strict=True)
    model.to(args.device).eval()
    transform = build_transforms(224, is_train=False)
    scores = []
    with torch.inference_mode():
        for start in range(0, len(paths), 32):
            batch = []
            for path in paths[start:start+32]:
                with Image.open(path) as image:
                    batch.append(transform(image.convert("RGB")))
            logits = model(torch.stack(batch).to(args.device)).float().cpu()
            if not torch.isfinite(logits).all():
                raise ValueError(f"Non-finite scores in batch starting at {start}")
            scores.extend(logits.tolist())
    frame = pd.DataFrame(scores, columns=["score_" + cls for cls in CLASSES])
    frame.insert(0, "path", [str(p.relative_to(args.images)) for p in paths])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, mode="x", index=False)
    print(f"Exported {len(paths)} raw score vectors to {args.output}")


if __name__ == "__main__":
    main()
