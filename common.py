"""Loading and scoring shared by the baseline and the U-Net."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).parent


def load(split):
    """Yield (name, RGB image 0..1, boolean wound mask) for 'fit', 'val' or 'test'."""
    with open(ROOT / "splits.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    for r in rows:
        d = ROOT / "data" / r["folder"]
        image = np.array(Image.open(d / "images" / r["file"]).convert("RGB"), np.float32) / 255
        mask = np.array(Image.open(d / "labels" / r["file"]).convert("L")) > 127
        yield r["file"], image, mask


def dice_iou(tp, fp, fn):
    """Works on numbers or arrays. No wound and none predicted counts as 1."""
    tp, fp, fn = (np.asarray(x, float) for x in (tp, fp, fn))
    with np.errstate(invalid="ignore"):
        dice = np.where(tp + fp + fn == 0, 1.0, 2 * tp / (2 * tp + fp + fn))
        iou = np.where(tp + fp + fn == 0, 1.0, tp / (tp + fp + fn))
    return dice, iou


def summarise(tp, fp, fn):
    """tp/fp/fn: one count per image. Headline is the per-image mean; pooled adds all pixels first."""
    dice, iou = dice_iou(tp, fp, fn)
    pooled_dice, pooled_iou = dice_iou(np.sum(tp), np.sum(fp), np.sum(fn))
    return {"dice": float(dice.mean()), "iou": float(iou.mean()),
            "pooled_dice": float(pooled_dice), "pooled_iou": float(pooled_iou)}


if __name__ == "__main__":
    d, i = dice_iou([2, 0, 0], [1, 0, 5], [1, 0, 0])
    assert np.allclose(d, [2 / 3, 1, 0]) and np.allclose(i, [0.5, 1, 0])
    print("ok")
