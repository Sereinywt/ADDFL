import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from scipy.stats import mannwhitneyu

from src.common import (
    load_config,
    load_json,
    resolve_dataset_paths,
    FolderImageDataset,
    build_model,
)

CONFIG = "config/revision_config_kmnist_resnet18_retrained.json"
SEED = 42
DEVICE = "cuda:0"

ROOT = Path("outputs")
CLEAN_CKPT = (
    ROOT / "checkpoints/retrained_kmnist_resnet18/model_clean.pth"
)
ADV_CKPT = (
    ROOT / "checkpoints/retrained_kmnist_resnet18/"
    "RandomLabelNoise/model_adv.pth"
)

def stratified_split(rows, num_classes, ratio=0.1, seed=42):
    labels = np.asarray([int(r[1]) for r in rows])
    rng = np.random.default_rng(seed)

    train_idx, val_idx = [], []

    for c in range(num_classes):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)

        n_val = max(1, int(round(len(idx) * ratio)))

        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    return train_idx, val_idx


def summarize(values):
    a = np.asarray(values, dtype=float)

    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "median": float(np.median(a)),
        "q90": float(np.quantile(a, 0.90)),
    }


def main():
    cfg = load_config(CONFIG)

    paths = resolve_dataset_paths(
        cfg, "KMNIST", "RandomLabelNoise"
    )

    class_map = load_json(paths["class_path"])
    num_classes = len(class_map)

    transform = T.Compose([
        T.Grayscale(num_output_channels=1),
        T.ToTensor(),
        T.Normalize((0.5,), (0.5,)),
    ])

    clean_ds = FolderImageDataset(
        paths["clean_train_root"],
        class_map,
        transform,
        [28, 28, 1],
    )

    noisy_ds = FolderImageDataset(
        paths["noisy_root"],
        class_map,
        transform,
        [28, 28, 1],
    )

    clean_ids = [Path(r[0]).name for r in clean_ds.rows]
    noisy_ids = [Path(r[0]).name for r in noisy_ds.rows]

    assert len(clean_ids) == len(set(clean_ids))
    assert len(noisy_ids) == len(set(noisy_ids))
    assert set(clean_ids) == set(noisy_ids)

    noisy_label_map = {
        Path(r[0]).name: int(r[1])
        for r in noisy_ds.rows
    }

    clean_label_map = {
        Path(r[0]).name: int(r[1])
        for r in clean_ds.rows
    }

    fault_path = Path(paths["noisy_root"]) / "name2isfault.json"
    fault_map = json.loads(fault_path.read_text(encoding="utf-8"))

    assert set(clean_ids).issubset(fault_map)

    fault_map = {
        str(k): int(v) for k, v in fault_map.items()
    }

    train_idx, val_idx = stratified_split(
        clean_ds.rows, num_classes, 0.1, SEED
    )

    # Verify that the noise mask agrees with the actual label changes.
    consistency_errors = 0

    for i in val_idx:
        sid = clean_ids[i]
        true_label = int(clean_ds.rows[i][1])
        noisy_label = noisy_label_map[sid]
        is_fault = fault_map[sid]

        if int(noisy_label != true_label) != is_fault:
            consistency_errors += 1

    print("Validation samples:", len(val_idx))
    print("Noise-mask consistency errors:", consistency_errors)

    if consistency_errors:
        raise RuntimeError(
            "Fault mask and actual noisy labels do not match."
        )

    model_clean = build_model(
        cfg, "KMNIST", "ResNet18", num_classes
    )
    model_adv = build_model(
        cfg, "KMNIST", "ResNet18", num_classes
    )

    model_clean.load_state_dict(
        torch.load(CLEAN_CKPT, map_location="cpu"),
        strict=True,
    )

    model_adv.load_state_dict(
        torch.load(ADV_CKPT, map_location="cpu"),
        strict=True,
    )

    model_clean.to(DEVICE).eval()
    model_adv.to(DEVICE).eval()

    loader = DataLoader(
        Subset(clean_ds, val_idx),
        batch_size=256,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    groups = {
        "clean_samples": {
            "distance": [],
            "disagreement": [],
            "clean_correct": [],
            "adv_correct": [],
            "clean_loss": [],
            "adv_loss": [],
            "clean_loss_noisy_label": [],
            "adv_loss_noisy_label": [],
            "signed_loss_gap_noisy_label": [],
            "abs_loss_gap_noisy_label": [],
        },
        "faulty_samples": {
            "distance": [],
            "disagreement": [],
            "clean_correct": [],
            "adv_correct": [],
            "clean_loss": [],
            "adv_loss": [],
            "clean_loss_noisy_label": [],
            "adv_loss_noisy_label": [],
            "signed_loss_gap_noisy_label": [],
            "abs_loss_gap_noisy_label": [],
        },
    }

    with torch.inference_mode():
        for x, y, batch_paths in loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            logits_c = model_clean(x)
            logits_a = model_adv(x)

            pc = torch.softmax(logits_c, dim=1)
            pa = torch.softmax(logits_a, dim=1)

            pred_c = logits_c.argmax(1)
            pred_a = logits_a.argmax(1)

            distance = torch.linalg.vector_norm(
                pc - pa, dim=1
            )

            disagreement = (pred_c != pred_a).float()

            loss_c = F.cross_entropy(
                logits_c, y, reduction="none"
            )
            loss_a = F.cross_entropy(
                logits_a, y, reduction="none"
            )

            ids = [Path(str(p)).name for p in batch_paths]

            # Reproduce the original ADDFL loss computation:
            # both models use the observed noisy labels.
            y_noisy = torch.tensor(
                [noisy_label_map[sid] for sid in ids],
                dtype=torch.long,
                device=DEVICE,
            )

            loss_c_noisy = F.cross_entropy(
                logits_c, y_noisy, reduction="none"
            )
            loss_a_noisy = F.cross_entropy(
                logits_a, y_noisy, reduction="none"
            )

            signed_gap = loss_a_noisy - loss_c_noisy
            absolute_gap = signed_gap.abs()

            for i, sid in enumerate(ids):
                group = (
                    "faulty_samples"
                    if fault_map[sid] == 1
                    else "clean_samples"
                )

                g = groups[group]

                g["distance"].append(distance[i].item())
                g["disagreement"].append(
                    disagreement[i].item()
                )
                g["clean_correct"].append(
                    float(pred_c[i] == y[i])
                )
                g["adv_correct"].append(
                    float(pred_a[i] == y[i])
                )
                g["clean_loss"].append(loss_c[i].item())
                g["adv_loss"].append(loss_a[i].item())

                g["clean_loss_noisy_label"].append(
                    loss_c_noisy[i].item()
                )
                g["adv_loss_noisy_label"].append(
                    loss_a_noisy[i].item()
                )
                g["signed_loss_gap_noisy_label"].append(
                    signed_gap[i].item()
                )
                g["abs_loss_gap_noisy_label"].append(
                    absolute_gap[i].item()
                )

    result = {}

    for name, values in groups.items():
        result[name] = {
            key: summarize(v)
            for key, v in values.items()
        }

    fault_d = np.asarray(
        groups["faulty_samples"]["distance"]
    )
    clean_d = np.asarray(
        groups["clean_samples"]["distance"]
    )

    fault_dis = np.asarray(
        groups["faulty_samples"]["disagreement"]
    )
    clean_dis = np.asarray(
        groups["clean_samples"]["disagreement"]
    )

    test = mannwhitneyu(
        fault_d,
        clean_d,
        alternative="greater",
    )

    cliff_delta = (
        2 * test.statistic /
        (len(fault_d) * len(clean_d)) - 1
    )

    result["statistical_comparison"] = {
        "faulty_mean_distance": float(fault_d.mean()),
        "clean_mean_distance": float(clean_d.mean()),
        "distance_ratio": float(
            fault_d.mean() / max(clean_d.mean(), 1e-12)
        ),
        "faulty_disagreement": float(fault_dis.mean()),
        "clean_disagreement": float(clean_dis.mean()),
        "disagreement_difference": float(
            fault_dis.mean() - clean_dis.mean()
        ),
        "mann_whitney_u": float(test.statistic),
        "p_value": float(test.pvalue),
        "cliffs_delta": float(cliff_delta),
    }

    # Statistical comparison of the original ADDFL loss-difference feature.
    faulty_signed = np.asarray(
        groups["faulty_samples"]["signed_loss_gap_noisy_label"]
    )
    clean_signed = np.asarray(
        groups["clean_samples"]["signed_loss_gap_noisy_label"]
    )

    faulty_abs = np.abs(faulty_signed)
    clean_abs = np.abs(clean_signed)

    signed_test = mannwhitneyu(
        faulty_signed, clean_signed, alternative="two-sided"
    )
    abs_test = mannwhitneyu(
        faulty_abs, clean_abs, alternative="greater"
    )

    n1, n0 = len(faulty_signed), len(clean_signed)

    result["noisy_label_loss_comparison"] = {
        "faulty_signed_gap": summarize(faulty_signed),
        "clean_signed_gap": summarize(clean_signed),
        "faulty_absolute_gap": summarize(faulty_abs),
        "clean_absolute_gap": summarize(clean_abs),
        "signed_gap_mann_whitney_p": float(signed_test.pvalue),
        "signed_gap_cliffs_delta": float(
            2 * signed_test.statistic / (n1 * n0) - 1
        ),
        "absolute_gap_mann_whitney_p": float(abs_test.pvalue),
        "absolute_gap_cliffs_delta": float(
            2 * abs_test.statistic / (n1 * n0) - 1
        ),
    }

    result["metadata"] = {
        "dataset": "KMNIST",
        "model": "ResNet18",
        "noise": "RandomLabelNoise",
        "seed": SEED,
        "validation_size": len(val_idx),
        "faulty_count": len(fault_d),
        "clean_count": len(clean_d),
        "noise_ratio": len(fault_d) / len(val_idx),
        "noise_mask_consistency_errors": consistency_errors,
    }

    out = (
        ROOT / "diagnostics/retrained_kmnist_resnet18/"
        "fault_stratified_noisylabel.json"
    )

    out.parent.mkdir(parents=True, exist_ok=True)

    out.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("\nSaved:", out)


if __name__ == "__main__":
    main()
