"""Baseline: logistic regression on one pixel's colour (R, G, B). No shape, no context."""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from common import ROOT, load, summarise

PIXELS_PER_IMAGE = 2000  # a random sample; three features do not need every pixel
THRESHOLDS = np.arange(1, 100) / 100


def main():
    rng = np.random.default_rng(0)
    X, y = [], []
    for _, image, mask in load("fit"):
        i = rng.choice(mask.size, PIXELS_PER_IMAGE, replace=False)
        X.append(image.reshape(-1, 3)[i])
        y.append(mask.ravel()[i])
    model = LogisticRegression().fit(np.concatenate(X), np.concatenate(y))

    # per image and threshold: how many wound (tp) and non-wound (fp) pixels score at least that high
    edges = np.r_[0, THRESHOLDS, 1.01]
    tp, fp, fn = [], [], []
    for _, image, mask in load("val"):
        p = model.predict_proba(image.reshape(-1, 3))[:, 1]
        hit, false = (np.histogram(p[m], edges)[0][::-1].cumsum()[::-1][1:] for m in (mask.ravel(), ~mask.ravel()))
        tp.append(hit)
        fp.append(false)
        fn.append(mask.sum() - hit)
    tp, fp, fn = map(np.array, (tp, fp, fn))

    results = [summarise(tp[:, k], fp[:, k], fn[:, k]) for k in range(len(THRESHOLDS))]
    best = max(range(len(THRESHOLDS)), key=lambda k: results[k]["dice"])
    nothing = summarise(0 * tp[:, 0], 0 * fp[:, 0], tp[:, 0] + fn[:, 0])

    out = {"coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
           "threshold": float(THRESHOLDS[best]), "val": results[best], "val_predict_nothing": nothing}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "baseline.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
