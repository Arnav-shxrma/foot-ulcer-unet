"""Write splits.csv (fit / val / test), keeping look-alike images in one split.

test = the official FUSeg validation folder (the official test folder has no masks).
fit/val come from the official train folder, minus anything linked to a test image.
No patient IDs exist, so image similarity is only a partial stand-in for them.
"""
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).parent
# Chosen by eye: pairs above this were nearly always the same foot.
THRESHOLD = 0.83


def signature(path):
    g = Image.open(path).convert("L")
    g = g.crop(g.point(lambda v: 255 if v > 8 else 0).getbbox())  # ignore black padding
    v = np.array(g.resize((32, 32)), float).ravel()
    v -= v.mean()
    return v / np.linalg.norm(v)


def groups(vectors, threshold):
    """Connected components: A~B and B~C puts A, B and C together."""
    parent = list(range(len(vectors)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.nonzero(np.triu(vectors @ vectors.T, 1) > threshold)):
        parent[find(i)] = find(j)
    out = {}
    for i in range(len(vectors)):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


def main():
    files = [p for d in ("train", "validation") for p in sorted((ROOT / "data" / d / "images").glob("*.png"))]
    assert len(files) == 1010, f"expected 1010 images, found {len(files)}"
    found = groups(np.array([signature(p) for p in files]), THRESHOLD)

    split, free, dropped = {}, [], 0
    for g in found:
        test = [i for i in g if files[i].parts[-3] == "validation"]
        if test:
            split.update({i: "test" for i in test})
            dropped += len(g) - len(test)
        else:
            free.append(g)

    random.Random(0).shuffle(free)
    n_val = round(0.2 * sum(map(len, free)))
    count = 0
    for g in free:
        name = "val" if count < n_val else "fit"
        count += len(g) if name == "val" else 0
        split.update({i: name for i in g})

    for g in found:
        assert len({split[i] for i in g if i in split}) <= 1, "a group spans two splits"

    with open(ROOT / "splits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "folder", "file"])
        for i in sorted(split):
            w.writerow([split[i], files[i].parts[-3], files[i].name])

    n = list(split.values())
    print({s: n.count(s) for s in ("fit", "val", "test")}, "dropped from train:", dropped)
    print("groups:", len(found), "largest:", sorted(map(len, found))[-5:])


if __name__ == "__main__":
    main()
