#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only ADDFL feature/output auditor (standard-library + NumPy only).

Example (run from ADDFL project root):
    python ADDFL_audit_v3.py \
      --base dataset/RandomLabelNoise/CIFAR10/feature/ResNet18 \
      --faults dataset/RandomLabelNoise/CIFAR10/train/name2isfault.json \
      --ranking dataset/RandomLabelNoise/CIFAR10/results/ResNet18/noManual_sorted_score_list.json \
      --report audit_cifar10.json

Works with both a 3C+11 (two-model) and a 5C+7 (four-model) feature layout.
It only READS experiment artifacts. --report creates a *new* audit JSON file.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import numpy as np


def load_json(path):
    with open(path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def optional_path(explicit, base, filename):
    path = Path(explicit) if explicit is not None else base / filename
    if explicit is not None and not path.is_file():
        raise FileNotFoundError('Specified file does not exist: ' + str(path))
    return path if path.is_file() else None


def sample_id(value):
    name = str(value).replace('\\', '/').rsplit('/', 1)[-1]
    match = re.search(r'__(\d+\.(?:png|jpg|jpeg|bmp))$', name, flags=re.I)
    return match.group(1) if match else name


def numerical_summary(values):
    x = np.asarray(values, dtype=np.float64)
    return {'min': float(np.min(x)), 'mean': float(np.mean(x)),
            'median': float(np.median(x)), 'max': float(np.max(x))}


def probability_summary(p):
    return {'min': float(p.min()), 'max': float(p.max()),
            'maximum_row_sum_error': float(np.max(np.abs(p.sum(axis=1) - 1)))}


def check_two_model_features(features, classes):
    c = classes
    p0, labels, p1 = features[:, :c], features[:, c:2*c], features[:, 2*c:3*c]
    extra = features[:, 3*c:]
    idx = labels.argmax(axis=1)
    tiny = 1e-12
    entropy0 = -(p0 * np.log(np.clip(p0, tiny, 1))).sum(axis=1)
    entropy1 = -(p1 * np.log(np.clip(p1, tiny, 1))).sum(axis=1)
    # Fields are in the exact order of adversarial.py Feature_Summary().
    derived = [
        -np.log(np.clip(p0[np.arange(len(features)), idx], tiny, 1)),
        -np.log(np.clip(p1[np.arange(len(features)), idx], tiny, 1)),
        entropy0, entropy1, p0.max(axis=1), p1.max(axis=1),
        np.linalg.norm(p0 - p1, axis=1),
        extra[:, 1] - extra[:, 0],
        extra[:, 3] - extra[:, 2],
        extra[:, 5] - extra[:, 4],
        (p0.argmax(axis=1) == p1.argmax(axis=1)).astype(float),
    ]
    fields = ['original_loss', 'adversarial_loss', 'original_entropy',
              'adversarial_entropy', 'original_confidence', 'adversarial_confidence',
              'delta_p', 'delta_loss', 'delta_entropy', 'delta_confidence', 'agreement']
    return {
        'schema': '3C+11_two_model',
        'original_probabilities': probability_summary(p0),
        'adversarial_probabilities': probability_summary(p1),
        'feature_max_errors': {name: float(np.max(np.abs(extra[:, j] - v)))
                               for j, (name, v) in enumerate(zip(fields, derived))},
        'feature_violations_gt_1e-4': {name: int(np.sum(np.abs(extra[:, j] - v) > 1e-4))
                                     for j, (name, v) in enumerate(zip(fields, derived))},
        'delta_p': numerical_summary(derived[6]),
        'near_zero_delta_p_fraction': float(np.mean(derived[6] < 1e-8)),
    }


def check_four_model_features(features, classes):
    c = classes
    label_ids = features[:, c:2*c].argmax(axis=1)
    blocks = [features[:, :c], features[:, 2*c:3*c],
              features[:, 3*c:4*c], features[:, 4*c:5*c]]
    checks = []
    for i, p in enumerate(blocks):
        shifted = p - p.max(axis=1, keepdims=True)
        # This is CrossEntropyLoss(p, y), i.e. CE applied to already-softmaxed p.
        ce_on_probs = np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(p)), label_ids]
        proper_ce = -np.log(np.clip(p[np.arange(len(p)), label_ids], 1e-12, 1))
        recorded = features[:, 5*c+3+i]
        checks.append({
            'model_block': i + 1,
            'probabilities': probability_summary(p),
            'ce_on_probabilities_max_error': float(np.max(np.abs(recorded - ce_on_probs))),
            'correct_ce_from_probabilities_max_error': float(np.max(np.abs(recorded - proper_ce))),
        })
    return {'schema': '5C+7_four_model_legacy',
            'zero_only_columns': [j for j in range(5*c, 5*c+3)
                                  if np.all(features[:, j] == 0)],
            'model_blocks': checks}


def parse_ranking(values):
    if not isinstance(values, list):
        raise ValueError('Ranking must be a JSON list')
    if not values:
        return [], None
    if isinstance(values[0], (list, tuple)):
        names, scores = [], []
        for row in values:
            if len(row) != 2:
                raise ValueError('Ranking pair must have [sample_name, score]')
            names.append(sample_id(row[0]))
            scores.append(float(row[1]))
        return names, scores
    if isinstance(values[0], str):
        return [sample_id(v) for v in values], None
    raise ValueError('Ranking format is not supported: expected sample names or [name, score] pairs')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', type=Path, default=Path('.'))
    parser.add_argument('--feature', type=Path)
    parser.add_argument('--image-list', type=Path)
    parser.add_argument('--gt-list', type=Path)
    parser.add_argument('--random-index', type=Path)
    parser.add_argument('--faults', type=Path)
    parser.add_argument('--ranking', type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()

    base = args.base
    feature_path = optional_path(args.feature, base, 'full_Feature.json')
    if feature_path is None:
        parser.error('full_Feature.json not found. Check --base or specify --feature')
    features = np.asarray(load_json(feature_path), dtype=np.float64)
    if features.ndim != 2 or len(features) == 0:
        parser.error('full_Feature.json must contain a nonempty two-dimensional matrix')
    n, dim = features.shape
    report = {'feature_file': str(feature_path), 'sample_count': n,
              'feature_dimension': dim, 'finite_fraction': float(np.isfinite(features).mean())}
    if not np.isfinite(features).all():
        raise ValueError('Feature matrix contains NaN/Infinity; stop and inspect input')

    gt_path = optional_path(args.gt_list, base, 'gt_list.json')
    gt = np.asarray(load_json(gt_path), dtype=int) if gt_path is not None else None
    if gt is not None and len(gt) != n:
        raise ValueError(f'gt_list length {len(gt)} differs from feature rows {n}')
    # Infer class count from the schema and verify the observed-label one-hot block.
    # max(gt)+1 alone is unsafe for small/filtered experiments missing some classes.
    candidates = []
    for offset, multiplier in ((11, 3), (7, 5)):
        if (dim - offset) % multiplier == 0:
            c = (dim - offset) // multiplier
            if c > 1 and (gt is None or c > int(gt.max())):
                block = features[:, c:2*c]
                if block.shape[1] == c and np.allclose(block.sum(axis=1), 1, atol=1e-6) \
                        and np.all((block == 0) | (block == 1)):
                    candidates.append(c)
    if len(set(candidates)) != 1:
        raise ValueError('Cannot uniquely infer feature schema/classes from observed-label block')
    classes = candidates[0]
    report['classes'] = classes

    if dim == 3 * classes + 11:
        report.update(check_two_model_features(features, classes))
    elif dim == 5 * classes + 7:
        report.update(check_four_model_features(features, classes))
    else:
        report['schema'] = 'unknown'
        report['expected_two_model_columns'] = 3 * classes + 11
        report['expected_legacy_four_model_columns'] = 5 * classes + 7
    observed = features[:, classes:2*classes]
    observed_ids = observed.argmax(axis=1)
    report['onehot_fraction'] = float(np.mean(np.isclose(observed.sum(axis=1), 1)
                                               & np.all((observed == 0) | (observed == 1), axis=1)))
    if gt is not None:
        report['gt_list_label_mismatch_count'] = int(np.sum(observed_ids != gt))

    image_path = optional_path(args.image_list, base, 'image_list.json')
    images = load_json(image_path) if image_path is not None else None
    if images is not None:
        report['image_list_count'] = len(images)
        report['duplicate_image_path_count'] = len(images) - len(set(images))
        ids = [sample_id(x) for x in images]
        report['duplicate_normalized_id_count'] = len(ids) - len(set(ids))
        if len(images) == n:
            # Class directory is a relative path component, not the canonical sample ID.
            directory_ids = [str(x).replace('\\', '/').split('/')[0] for x in images]
            if all(s.isdigit() for s in directory_ids):
                report['class_directory_vs_label_mismatch_count'] = int(
                    np.sum(np.asarray(directory_ids, dtype=int) != observed_ids))

    ref_path = optional_path(args.random_index, base, 'random_index.json')
    if ref_path is not None:
        reference = np.asarray(load_json(ref_path), dtype=int)
        report['reference_index_count'] = len(reference)
        if len(reference) and reference.min() >= 0 and reference.max() < n:
            report['reference_count_per_class'] = np.bincount(observed_ids[reference], minlength=classes).tolist()
        elif len(reference):
            report['reference_index_out_of_bounds'] = True

    faults = None
    if args.faults is not None:
        if not args.faults.is_file():
            raise FileNotFoundError('Fault-marker file not found: ' + str(args.faults))
        raw_faults = load_json(args.faults)
        faults = {}
        collisions = 0
        for k, v in raw_faults.items():
            key = sample_id(k)
            value = int(v is True or str(v).lower() in ('1', 'true'))
            if key in faults and faults[key] != value:
                collisions += 1
            faults[key] = value
        report['fault_marker_count'] = len(faults)
        report['fault_positive_count'] = sum(faults.values())
        report['fault_marker_key_conflicts'] = collisions
        if images is not None:
            report['unmatched_image_fault_ids'] = sum(sample_id(x) not in faults for x in images)

    if args.ranking is not None:
        if not args.ranking.is_file():
            raise FileNotFoundError('Ranking file not found: ' + str(args.ranking))
        rank_names, scores = parse_ranking(load_json(args.ranking))
        report['ranking_count'] = len(rank_names)
        report['ranking_duplicate_id_count'] = len(rank_names) - len(set(rank_names))
        if images is not None:
            image_ids = set(map(sample_id, images))
            report['ranking_and_feature_same_sample_ids'] = set(rank_names) == image_ids
            report['ranking_missing_feature_ids'] = len(set(rank_names) - image_ids)
        if faults is not None:
            report['ranking_unmatched_fault_ids'] = sum(x not in faults for x in rank_names)
            if rank_names and all(x in faults for x in rank_names):
                y = np.array([faults[x] for x in rank_names], dtype=np.int64)
                total = int(y.sum())
                report['ranking_actual_fault_count'] = total
                if total:
                    # PoBL@10% uses the first ceil(0.1 * n) samples (same strict inequality as original).
                    k = int(np.ceil(0.1 * len(y)))
                    report['pobl_at_10_percent'] = float(y[:k].sum() / total)
                    report['precision_at_10_percent'] = float(y[:k].mean())
        if scores is not None:
            report['ranking_scores_nonincreasing'] = bool(np.all(np.diff(scores) <= 1e-12))

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        if args.report.resolve() == feature_path.resolve():
            raise ValueError('Refusing to overwrite feature input with audit report')
        with open(args.report, 'w', encoding='utf-8') as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
        print('Audit saved: ' + str(args.report), file=sys.stderr)


if __name__ == '__main__':
    main()
