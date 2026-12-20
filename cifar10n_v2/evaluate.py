import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score


def evaluate(truth, ranking):
    truth = json.loads(Path(truth).read_text())
    pairs = json.loads(Path(ranking).read_text())

    names = [
        Path(str(p).replace('\\', '/')).name
        for p, s in pairs
    ]
    scores = np.asarray([s for p, s in pairs], dtype=float)

    if len(names) != len(truth) or len(set(names)) != len(names) or set(names) != set(truth):
        raise ValueError('Ranking must contain every sample exactly once')

    if not np.isfinite(scores).all() or np.any(scores[1:] > scores[:-1]):
        raise ValueError('Scores must be finite and descending')

    y = np.array([truth[n] for n in names])
    n = len(y)
    m = y.sum()

    assert 0 < m < n

    c = np.r_[0, np.cumsum(y)] / m
    k = np.ceil(np.arange(101) * n / 100).astype(int)
    ideal = np.minimum(k, m) / m
    trap = getattr(np, 'trapezoid', None) or np.trapz

    # PoBL at different inspection budgets
    pobl = {
        'PoBL10': float(c[n // 10]),
        'PoBL20': float(c[n // 5]),
        'PoBL50': float(c[n // 2])
    }

    return {
        **pobl,
        'RAUC': float(trap(c[k]) / trap(ideal)),
        'APFD': float(
            1 - (np.flatnonzero(y) + 1).sum() / (n * m)
            + 1 / (2 * n)
        ),
        'ROC_AUC': float(roc_auc_score(y, scores))
    }


if __name__ == '__main__':
    print(json.dumps(evaluate(*sys.argv[1:]), indent=2))
