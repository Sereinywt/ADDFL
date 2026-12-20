# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.16.2
#   kernelspec:
#     display_name: Python (ywtenv)
#     language: python
#     name: ywtenv
# ---

# +
# make_randomdatan_noise_copy.py
# -*- coding: utf-8 -*-
import os, json, random, shutil
from collections import defaultdict
import argparse
import cv2

def safe_mkdir(p):
    os.makedirs(p, exist_ok=True)

def copy_original_train_to_noise(root, dataset, noise_type="RandomDataNoise"):
    src = os.path.join(root, "OriginalTrainData", dataset, "train")
    dst_root = os.path.join(root, noise_type, dataset)
    dst = os.path.join(dst_root, "train")
    if not os.path.isdir(src):
        raise FileNotFoundError(f"原始训练集不存在: {src}")
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    safe_mkdir(dst_root)
    shutil.copytree(src, dst)
    return dst

def load_classes(root, dataset):
    dataset_lower = dataset.lower()
    class_json = os.path.join(root, f"{dataset_lower}_classes.json")

    if not os.path.exists(class_json):
        class_json = os.path.join(root, f"{dataset}_classes.json")

    if not os.path.exists(class_json):
        raise FileNotFoundError(f"类别 JSON 未找到: {class_json}")

    with open(class_json, "r", encoding="utf-8") as f:
        return json.load(f), class_json

def build_per_class_files(train_dir, class_names):
    per_class_files = {}
    total = 0
    for c in class_names:
        cdir = os.path.join(train_dir, c)
        if not os.path.isdir(cdir):
            raise FileNotFoundError(f"类别目录不存在: {cdir}")
        files = sorted([
            f for f in os.listdir(cdir)
            if os.path.isfile(os.path.join(cdir, f))
        ])
        if not files:
            raise RuntimeError(f"类别 {c} 文件为空")
        per_class_files[c] = files
        total += len(files)
    print(f"[INFO] 总计 {total} 张图片")
    return per_class_files

def build_noise_pool(root, noise_dataset):
    noise_root = os.path.join(root, "OriginalTrainData", noise_dataset, "train")
    if not os.path.isdir(noise_root):
        raise FileNotFoundError(f"噪声数据不存在: {noise_root}")
    noise_files = []
    for c in sorted(os.listdir(noise_root)):
        cdir = os.path.join(noise_root, c)
        if not os.path.isdir(cdir):
            continue
        for fname in os.listdir(cdir):
            fpath = os.path.join(cdir, fname)
            if os.path.isfile(fpath):
                noise_files.append(fpath)
    if not noise_files:
        raise RuntimeError("未找到噪声图片")
    print(f"[INFO] 载入噪声图片 {len(noise_files)} 张")
    return noise_files

def replace_with_noise_image(dst_path, noise_files, base_dataset, noise_dataset):
    noise_src = random.choice(noise_files)
    img = cv2.imread(noise_src)
    if img is None:
        raise RuntimeError(f"噪声图片读取失败: {noise_src}")

    base = base_dataset.upper()
    noise = noise_dataset.upper()

    # CIFAR10 <- MNIST/KMNIST：噪声图缩放成 32×32
    if base == "CIFAR10" and noise in ["MNIST", "KMNIST"]:
        img = cv2.resize(img, (32, 32))

    # MNIST/KMNIST <- CIFAR10：噪声图缩放成 28×28
    elif base in ["MNIST", "KMNIST"] and noise == "CIFAR10":
        img = cv2.resize(img, (28, 28))

    # MNIST <-> KMNIST 不用特别处理，都是 28×28

    cv2.imwrite(dst_path, img)

def gen_randomdata_noise_blockwise(
    root, dataset, noise_dataset,
    fault_ratio, json_save_path, seed
):
    random.seed(seed)

    classes, _ = load_classes(root, dataset)
    class_names = sorted(classes.keys(), key=lambda c: classes[c])

    noise_files = build_noise_pool(root, noise_dataset)
    noise_train_dir = os.path.join(root, "RandomDataNoise", dataset, "train")
    per_class_files = build_per_class_files(noise_train_dir, class_names)

    k_per_class = {
        c: max(1, int(len(per_class_files[c]) * fault_ratio))
        for c in class_names
    }

    name2isfault = {}
    for c in class_names:
        for fname in per_class_files[c]:
            name2isfault[fname] = 0

    total = 0
    faults = 0

    for c in class_names:
        prefix = per_class_files[c][:k_per_class[c]]
        print(f"[INFO] 类 {c}: 替换 {len(prefix)} 张")
        for fname in prefix:
            dst = os.path.join(noise_train_dir, c, fname)
            replace_with_noise_image(dst, noise_files, dataset, noise_dataset)
            name2isfault[fname] = 1
            total += 1
            faults += 1

    with open(json_save_path, "w", encoding="utf-8") as f:
        json.dump(name2isfault, f, indent=2, ensure_ascii=False)

    print(f"✅ RandomDataNoise 完成: 噪声 {faults} / 总样本 ~{sum(len(v) for v in per_class_files.values())}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/NVNUYucw/ywt/dataset")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--noise_dataset", default="MNIST")
    ap.add_argument("--ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1216)
    args = ap.parse_args()

    root = args.root.rstrip("/")

    noise_train_dir = copy_original_train_to_noise(root, args.dataset, "RandomDataNoise")
    print(f"已复制干净数据至 {noise_train_dir}")

    json_save_path = os.path.join(root, "RandomDataNoise", args.dataset, "train", "name2isfault.json")

    gen_randomdata_noise_blockwise(
        root=root,
        dataset=args.dataset,
        noise_dataset=args.noise_dataset,
        fault_ratio=args.ratio,
        json_save_path=json_save_path,
        seed=args.seed
    )

if __name__ == "__main__":
    main()

