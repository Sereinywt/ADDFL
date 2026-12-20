import os
import hashlib
import torch
import json
import numpy as np
from pathlib import Path
from collections import OrderedDict
from torch.utils.data import DataLoader
from torchvision import transforms
from scipy.optimize import linear_sum_assignment

from adversarial_phase1_rebuttal import (
    make_parser, default_paths, AdversarialPhase1,
    dataset, build_data_s_from_folder, safe_torch_load
)

ROOT = Path("/root/autodl-tmp/ywt/dataset")

args = make_parser().parse_args([
    "--data_root", str(ROOT),
    "--dataset_name", "KMNIST",
    "--noise_type", "RandomLabelNoise",
    "--model_name", "LeNet5",
    "--seed", "42",
    "--device", "cuda:0",
    "--batch_size", "256",
    "--num_workers", "4",
])

default_paths(args)
engine = AdversarialPhase1(args)

print("\n========== CLASS MAPPING ==========")
with open(args.class_path) as f:
    class_map = json.load(f)

print(json.dumps(class_map, ensure_ascii=False, indent=2))

print("\n========== DATA PATHS ==========")
print("Clean train:", args.train_clean_root)
print("Clean test:", args.test_root)
print("Checkpoint:", args.model_clean_path)

# 候选权重：只读取，不覆盖
candidates = [
    ROOT / "OriginalTrainData/KMNIST/LeNet5.pth",
    ROOT / "RandomLabelNoise/KMNIST/mutmodel_others/LeNet5/model_clean.pth",
    ROOT / "RandomDataNoise/KMNIST/mutmodel_others/LeNet5/model_clean.pth",
    ROOT / "SpecificLabelNoise/KMNIST/mutmodel_others/LeNet5/model_clean.pth",
    ROOT / "SpecificDataNoise/KMNIST/mutmodel_others/LeNet5/model_clean.pth",
    ROOT / "RandomLabelNoise/KMNIST/LeNet5.pth",
    ROOT / "RandomDataNoise/KMNIST/LeNet5.pth",
    ROOT / "SpecificLabelNoise/KMNIST/LeNet5.pth",
    ROOT / "SpecificDataNoise/KMNIST/LeNet5.pth",
]

# 按文件哈希去重
unique = OrderedDict()

for p in candidates:
    if not p.is_file():
        continue

    digest = hashlib.sha256(p.read_bytes()).hexdigest()

    if digest not in unique:
        unique[digest] = [p]
    else:
        unique[digest].append(p)

print("\nUnique checkpoints:", len(unique))

# 当前测试集
data_s = build_data_s_from_folder(
    args.test_root, args.class_path
)

def make_loader(transform):
    ds = dataset(
        root=args.test_root,
        classes_path=args.class_path,
        transform=transform,
        image_size=engine.image_size,
        image_set="",
        data_s=data_s,
    )
    return DataLoader(
        ds, batch_size=256, shuffle=False,
        num_workers=4, pin_memory=True
    )

transforms_to_test = {
    "original_model_args": engine.transform,
    "normalized_minus1_to1": transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
}

def evaluate(model, loader):
    model.eval()
    confusion = np.zeros(
        (engine.class_num, engine.class_num),
        dtype=np.int64
    )

    with torch.no_grad():
        for images, labels, _ in loader:
            images = images.to(engine.device)
            labels = labels.to(engine.device)

            logits = model(images)
            pred = logits.argmax(dim=1)

            for y, p in zip(
                labels.cpu().numpy(),
                pred.cpu().numpy()
            ):
                confusion[int(y), int(p)] += 1

    total = confusion.sum()
    raw_acc = np.trace(confusion) / total

    row, col = linear_sum_assignment(-confusion)
    aligned_acc = confusion[row, col].sum() / total

    # pred class -> true class
    mapping = {
        int(c): int(r) for r, c in zip(row, col)
    }

    return raw_acc, aligned_acc, mapping, confusion


for digest, paths in unique.items():

    checkpoint = paths[0]

    print("\n" + "=" * 65)
    print("CHECKPOINT:", checkpoint)
    print("SHA256:", digest[:20])

    model = engine._build_model()

    state = safe_torch_load(
        str(checkpoint), map_location=engine.device
    )

    state = engine._extract_state_dict(state)

    try:
        model.load_state_dict(state, strict=True)
    except Exception as e:
        print("[INCOMPATIBLE]", str(e)[:500])
        continue

    for transform_name, transform in transforms_to_test.items():

        loader = make_loader(transform)

        raw, aligned, mapping, cm = evaluate(
            model, loader
        )

        print(f"\nTransform: {transform_name}")
        print(f"Accuracy: {raw*100:.3f}%")
        print(f"Hungarian-aligned Accuracy: {aligned*100:.3f}%")
        print("Predicted class -> true class:", mapping)
        print("Confusion matrix:")
        print(cm)

    del model
    torch.cuda.empty_cache()

print("\n[DONE] Checkpoint diagnosis completed.")
