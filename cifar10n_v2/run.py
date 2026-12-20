import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def evaluate(truth, ranking):
    truth = json.loads(Path(truth).read_text(encoding="utf-8"))
    pairs = json.loads(Path(ranking).read_text(encoding="utf-8"))

    names = [
        Path(str(path).replace("\\", "/")).name
        for path, score in pairs
    ]
    scores = np.asarray([score for path, score in pairs], dtype=float)

    if (
        len(names) != len(truth)
        or len(set(names)) != len(names)
        or set(names) != set(truth)
    ):
        raise ValueError(
            "Ranking must contain every sample exactly once"
        )

    if not np.isfinite(scores).all() or np.any(scores[1:] > scores[:-1]):
        raise ValueError("Scores must be finite and descending")

    y = np.asarray([truth[name] for name in names], dtype=int)
    n = len(y)
    m = int(y.sum())

    if not 0 < m < n:
        raise ValueError(
            f"Both faulty and non-faulty samples are required; n={n}, m={m}"
        )

    # Cumulative proportion of faults found after inspecting k samples.
    c = np.r_[0, np.cumsum(y)] / m

    # Keep the original evaluator's budget convention:
    # PoBL10 used c[n // 10]. The same floor-based convention is
    # extended consistently to 20% and 50%.
    pobl = {
        "PoBL10": float(c[n // 10]),
        "PoBL20": float(c[n // 5]),
        "PoBL50": float(c[n // 2]),
    }

    k = np.ceil(np.arange(101) * n / 100).astype(int)
    ideal = np.minimum(k, m) / m
    trap = getattr(np, "trapezoid", None) or np.trapz

    rauc = float(trap(c[k]) / trap(ideal))
    apfd = float(
        1
        - (np.flatnonzero(y) + 1).sum() / (n * m)
        + 1 / (2 * n)
    )
    auc_roc = float(roc_auc_score(y, scores))

    return {
        **pobl,
        "RAUC": rauc,
        "APFD": apfd,
        "ROC_AUC": auc_roc,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(*sys.argv[1:]), indent=2))
