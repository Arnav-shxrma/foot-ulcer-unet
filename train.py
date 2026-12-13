"""Train the U-Net on fit; choose the epoch and threshold on val. Usage: train.py [epochs]"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from common import ROOT, load, summarise
from unet import UNet

SIZE, BATCH, LR = 256, 16, 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def tensors(split):
    """Images at SIZE for the network; masks kept at 512 so scores use the original pixels."""
    images, masks = [], []
    for _, image, mask in load(split):
        x = torch.from_numpy(image).permute(2, 0, 1)[None]
        images.append(F.interpolate(x, SIZE, mode="area")[0])
        masks.append(torch.from_numpy(mask)[None])
    return torch.stack(images), torch.stack(masks)


@torch.no_grad()
def predict(net, images):
    """Wound probability for every image, upsampled back to 512x512."""
    net.eval()
    for batch in images.split(BATCH):
        yield F.interpolate(net(batch.to(DEVICE)), 512, mode="bilinear").sigmoid().cpu()


def score(net, images, masks, threshold):
    p = torch.cat(list(predict(net, images))) >= threshold
    tp = (p & masks).sum((1, 2, 3)).numpy()
    return summarise(tp, p.sum((1, 2, 3)).numpy() - tp, masks.sum((1, 2, 3)).numpy() - tp)


def main(epochs):
    torch.manual_seed(0)
    x, y = tensors("fit")
    y = F.interpolate(y.float(), SIZE, mode="area").round()
    vx, vy = tensors("val")
    net = UNet().to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), LR)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    (ROOT / "results").mkdir(exist_ok=True)
    history, best = [], -1.0

    for epoch in range(1, epochs + 1):
        net.train()
        total = 0.0
        for i in torch.randperm(len(x)).split(BATCH):
            xb, yb = x[i].to(DEVICE), y[i].to(DEVICE)
            for dim in (2, 3):  # random flips, the only augmentation
                flip = torch.rand(len(i), 1, 1, 1, device=DEVICE) < 0.5
                xb, yb = torch.where(flip, xb.flip(dim), xb), torch.where(flip, yb.flip(dim), yb)
            logits = net(xb)
            p = logits.sigmoid()
            # cross-entropy judges each pixel; the Dice term stops the rare wound pixels being ignored
            dice = (2 * (p * yb).sum() + 1) / (p.sum() + yb.sum() + 1)
            loss = F.binary_cross_entropy_with_logits(logits, yb) + 1 - dice
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(i)
        schedule.step()
        val = score(net, vx, vy, 0.5)
        history.append({"epoch": epoch, "loss": total / len(x), "val_dice": val["dice"]})
        print(f"epoch {epoch:3d}  loss {total / len(x):.3f}  val dice {val['dice']:.3f}", flush=True)
        if val["dice"] > best:
            best, best_epoch = val["dice"], epoch
            torch.save(net.state_dict(), ROOT / "results" / "unet.pt")

    net.load_state_dict(torch.load(ROOT / "results" / "unet.pt", weights_only=True))
    by_threshold = {t: score(net, vx, vy, t) for t in (0.01, 0.02, 0.05, *(k / 10 for k in range(1, 10)))}
    threshold = max(by_threshold, key=lambda t: by_threshold[t]["dice"])
    out = {"size": SIZE, "batch": BATCH, "lr": LR, "epochs": epochs, "best_epoch": best_epoch,
           "threshold": threshold, "val": by_threshold[threshold], "history": history}
    (ROOT / "results" / "unet.json").write_text(json.dumps(out, indent=2))
    print("best epoch", best_epoch, "threshold", threshold, by_threshold[threshold])


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
