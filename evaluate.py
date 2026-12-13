"""Final scoring of both models on test. Settings come from the val runs; change nothing after seeing this."""
import csv
import json

import numpy as np
import torch

from common import ROOT, dice_iou, load, summarise
from train import DEVICE, predict, tensors
from unet import UNet


def main():
    results = ROOT / "results"
    b = json.loads((results / "baseline.json").read_text())
    u = json.loads((results / "unet.json").read_text())
    net = UNet().to(DEVICE)
    net.load_state_dict(torch.load(results / "unet.pt", weights_only=True))
    probs = torch.cat(list(predict(net, tensors("test")[0])))[:, 0].numpy()

    names, size, counts = [], [], {"nothing": [], "baseline": [], "unet": []}
    for (name, image, mask), p in zip(load("test"), probs, strict=True):
        z = image @ np.array(b["coef"], np.float32) + b["intercept"]
        preds = {"nothing": np.zeros_like(mask), "baseline": 1 / (1 + np.exp(-z)) >= b["threshold"],
                 "unet": p >= u["threshold"]}
        for model, pred in preds.items():
            counts[model].append(((pred & mask).sum(), (pred & ~mask).sum(), (~pred & mask).sum()))
        names.append(name)
        size.append(mask.mean())
    assert len(names) == 200

    size = np.array(size)
    out, per_image = {}, {}
    for model, c in counts.items():
        tp, fp, fn = np.array(c).T
        out[model] = summarise(tp, fp, fn)
        per_image[model] = dice_iou(tp, fp, fn)[0]
    d, wound = per_image["unet"], size > 0
    out["unet_detail"] = {
        "median_dice": float(np.median(d)), "zero": int((d == 0).sum()), "below_0.5": int((d < 0.5).sum()),
        "above_0.8": int((d > 0.8).sum()), "no_wound_images": int((~wound).sum()),
        "no_wound_correct": int((d[~wound] == 1).sum()),
        # wound images split into three equal groups by wound size
        "by_wound_size": [{"images": len(g), "max_wound_percent": float(100 * size[g].max()),
                           "mean_dice": float(d[g].mean())}
                          for g in np.array_split(np.argsort(size)[(~wound).sum():], 3)],
    }
    (results / "test.json").write_text(json.dumps(out, indent=2))
    with open(results / "test_per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "wound_percent", "baseline_dice", "unet_dice"])
        w.writerows(zip(names, (100 * size).round(3), per_image["baseline"].round(3), d.round(3)))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
