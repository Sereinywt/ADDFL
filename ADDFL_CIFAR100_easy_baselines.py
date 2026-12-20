#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export DeepGini and CleanLab rankings using only original-model predictions
already cached by ADDFL. No faulty/clean reference labels are used for ranking.
CIFAR-100 source features must be aligned to noManual_sorted_score_list.json.
CleanLab's in-sample predictions are a reproducible cache-based comparison;
proper out-of-sample CV predictions are preferred for a full CleanLab protocol.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def dump_ranking(names, scores, output):
    scores = np.asarray(scores, np.float64)
    if not np.all(np.isfinite(scores)):
        raise ValueError('Nonfinite score found')
    # Deterministic label-free tie break based on unique filename.
    order = np.lexsort((np.asarray(names, dtype=str), -scores))
    pairs = [[names[int(i)], float(scores[int(i)])] for i in order]
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pairs, ensure_ascii=False) + '\n', encoding='utf-8')
    print('[OK]', path, 'n=', len(pairs))


def main():
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--features', required=True)
    pa.add_argument('--ranking', required=True)
    pa.add_argument('--outdir', required=True)
    pa.add_argument('--methods', default='DeepGini',
                    help='Comma-separated: DeepGini,CleanLab,OriginalLoss')
    args = pa.parse_args()
    requested = set(s.strip() for s in args.methods.split(','))
    known = {'DeepGini','CleanLab','OriginalLoss'}
    if not requested or not requested <= known:
        raise ValueError('Unknown methods: '+str(requested-known))
    pairs = json.loads(Path(args.ranking).read_text(encoding='utf-8'))
    if not pairs or not all(isinstance(x,list) and len(x)==2 for x in pairs):
        raise ValueError('Expected sorted ADDFL [filename,score] ranking')
    names = [Path(str(x[0])).name for x in pairs]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate image filenames in ranking')
    print('[INFO] Reading sorted ADDFL cached features...',flush=True)
    X = np.asarray(json.loads(Path(args.features).read_text(encoding='utf-8')), dtype=np.float32)
    if X.ndim != 2 or X.shape != (len(names), 311):
        raise ValueError(f'Expected CIFAR100 shape ({len(names)}, 311), got {X.shape}')
    c = 100
    p = X[:,:c].astype(np.float64)
    observed = X[:,c:2*c]
    if not np.all(np.isfinite(p)) or np.max(np.abs(p.sum(1)-1)) > 1e-3 or np.min(p) < -1e-5:
        raise ValueError('First 100 features not a valid probability vector')
    if not np.allclose(observed.sum(axis=1), 1, atol=1e-4) or not np.all((observed>=-1e-5)&(observed<=1+1e-5)):
        raise ValueError('Middle 100 features are not one-hot observed labels')
    labels = np.argmax(observed, axis=1)
    recorded_loss = X[:,3*c].astype(np.float64)
    implied_loss = -np.log(np.maximum(p[np.arange(len(p)),labels],1e-35))
    abs_err = np.abs(implied_loss-recorded_loss)
    print(f'[CHECK] n={len(names)} C=100, max(p sum gap)={np.max(np.abs(p.sum(1)-1)):.3g}, '
          f'median loss gap={np.median(abs_err):.3g}, p99={np.quantile(abs_err,.99):.3g}')
    if np.median(abs_err)>1e-2:
        raise ValueError('Features and label probabilities misaligned')

    outdir = Path(args.outdir)
    if 'DeepGini' in requested:
        # Higher score means greater model output uncertainty.
        score = 1.0 - np.sum(p**2, axis=1)
        dump_ranking(names,score,outdir/'DeepGini.json')
    if 'OriginalLoss' in requested:
        dump_ranking(names,recorded_loss,outdir/'OriginalLoss.json')
    if 'CleanLab' in requested:
        try:
            from cleanlab.filter import find_label_issues
            from cleanlab.rank import get_label_quality_scores
            import cleanlab
        except ImportError as ex:
            raise SystemExit('CleanLab not installed. Run python -m pip install "cleanlab>=2.6,<3" first.\n'+str(ex))
        # Cleanlab confident learning issue detection (not merely 1 - p(observed)).
        # The issue mask is prioritized. Within each group samples are ordered by
        # self-confidence label-quality. Full ranking is needed for PoBL and RAUC.
        print('[INFO] Running CleanLab (in-sample cached probabilities)',flush=True)
        flag = find_label_issues(labels, p, filter_by='both', n_jobs=1)
        quality = get_label_quality_scores(labels, p, method='self_confidence')
        score = np.asarray(flag, dtype=np.float64) + (1.0 - quality)
        dump_ranking(names,score,outdir/'CleanLab.json')
        print('[INFO] CleanLab', getattr(cleanlab,'__version__','unknown'), 'flagged',int(np.sum(flag)), 'cases')
    print('[NOTE] Only original-model probability block was used (no adversarial features or fault-map).')
    print('[NOTE] Cached in-sample CleanLab != recommended out-of-fold CleanLab; label protocol clearly in manuscript.')

if __name__ == '__main__':
    main()
