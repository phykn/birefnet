import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.io import read_image, read_sample
from src.device import pick_device
from src.draw import PALETTE, colorize, overlay, show
from src.model.checkpoint import load_model
from src.predict import predict


def main():
    parser = argparse.ArgumentParser(
        description="Predict images, print class area fractions, and save or show "
        "the class maps"
    )
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument(
        "--image", type=Path, required=True, help="Image file or folder of images"
    )
    parser.add_argument(
        "--mask", type=Path, help="Optional ground-truth mask for a single image"
    )
    parser.add_argument(
        "--out", type=Path, help="Save class maps here as palette PNGs, no window"
    )
    parser.add_argument(
        "--device",
        help="Defaults to CUDA, then Apple GPU, then CPU, whichever is present",
    )
    parser.add_argument("--tiles", type=int, nargs="+", default=[1])
    parser.add_argument(
        "--class-id", type=int, help="Also show this class's probability map"
    )
    args = parser.parse_args()
    if args.image.is_dir():
        files = (p for p in args.image.iterdir() if p.is_file())
        paths = sorted(p for p in files if not p.name.startswith("."))
    else:
        paths = [args.image]
    if args.out and len({p.stem for p in paths}) != len(paths):
        parser.error("--out needs unique file stems in --image")
    if args.mask and len(paths) != 1:
        parser.error("--mask needs a single --image file")
    device = torch.device(args.device) if args.device else pick_device()
    model = load_model(args.weight, device)
    if args.class_id is not None and not 0 <= args.class_id < model.num_classes:
        parser.error(f"--class-id must be in [0, {model.num_classes})")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    for path in paths:
        if args.mask:
            image, target = read_sample((path, args.mask), model.num_classes)
        else:
            image = read_image(path)
        result = predict(model, image, tiles=args.tiles)
        classes = result["classes"]
        areas = np.bincount(classes.ravel(), minlength=model.num_classes)
        areas = areas / classes.size
        print(path.name, " ".join(f"class_{i}={a:.6f}" for i, a in enumerate(areas)))
        if args.out:
            indexed = Image.fromarray(classes.astype(np.uint8), mode="P")
            indexed.putpalette(PALETTE.flatten().tolist())
            indexed.save(args.out / f"{path.stem}.png")
    if args.out or len(paths) != 1:
        return
    panels = [image, colorize(target)] if args.mask else [image]
    colors = colorize(classes)
    panels += [colors, overlay(image, colors)]
    if args.class_id is not None:
        panels.append(np.rint(result["probs"][args.class_id] * 255).astype(np.uint8))
    show([panels])


if __name__ == "__main__":
    main()
