# make_specificdata_noise_kmnist_singlelabel.py
# -*- coding: utf-8 -*-
import os
import json
import shutil
import argparse
import random
import cv2


def safe_mkdir(p):
    os.makedirs(p, exist_ok=True)


def copy_original_train_to_noise(root, dataset, noise_type="SpecificDataNoise"):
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


def get_sorted_numeric_filenames(cls_dir):
    items = []
    for fname in os.listdir(cls_dir):
        fpath = os.path.join(cls_dir, fname)
        if not os.path.isfile(fpath):
            continue
        stem, _ = os.path.splitext(fname)
        try:
            idx = int(stem)
        except ValueError:
            continue
        items.append((idx, fname))
    items.sort(key=lambda x: x[0])
    return [fname for _, fname in items]


def build_noise_pool(root, noise_dataset):
    noise_root = os.path.join(root, "OriginalTrainData", noise_dataset, "train")
    if not os.path.isdir(noise_root):
        raise FileNotFoundError(f"噪声数据不存在: {noise_root}")

    noise_files = []
    for c in sorted(os.listdir(noise_root)):
        cdir = os.path.join(noise_root, c)
        if not os.path.isdir(cdir): continue
        for fname in os.listdir(cdir):
            fpath = os.path.join(cdir, fname)
            if os.path.isfile(fpath):
                noise_files.append(fpath)

    if not noise_files:
        raise RuntimeError("噪声数据集为空")

    print(f"[INFO] 载入噪声图片 {len(noise_files)} 张")
    return noise_files


def replace_with_noise_image(dst_path, noise_files):
    noise_src = random.choice(noise_files)
    img = cv2.imread(noise_src)
    if img is None:
        raise RuntimeError(f"噪声图片读取失败: {noise_src}")

    # KMNIST 是 28×28
    img = cv2.resize(img, (28, 28))
    cv2.imwrite(dst_path, img)


def rebuild_name2isfault(train_dir, noise_set):
    name2isfault = {}
    for c in os.listdir(train_dir):
        cls_dir = os.path.join(train_dir, c)
        if not os.path.isdir(cls_dir): continue
        for fname in os.listdir(cls_dir):
            if os.path.isfile(os.path.join(cls_dir, fname)):
                name2isfault[fname] = 1 if fname in noise_set else 0
    return name2isfault


def make_specific_data_noise(root, dataset, noise_dataset, target_label, ratio):
    train_dir = os.path.join(root, "SpecificDataNoise", dataset, "train")
    cls_dir = os.path.join(train_dir, str(target_label))

    if not os.path.isdir(cls_dir):
        raise FileNotFoundError(f"找不到类别目录: {cls_dir}")

    # CIFAR10 噪声池
    noise_files = build_noise_pool(root, noise_dataset)

    # KMNIST 类别内部文件
    fnames = get_sorted_numeric_filenames(cls_dir)

    n_noise = max(1, int(len(fnames) * ratio))
    selected = fnames[:n_noise]  # 取最前 5%（也可以改成随机）

    print(f"[INFO] 在类别 {target_label} 中总样本 {len(fnames)}，将替换前 {n_noise} 个样本")

    # 替换图像（但不改变标签）
    for fname in selected:
        dst = os.path.join(cls_dir, fname)
        replace_with_noise_image(dst, noise_files)

    # 写噪声标记
    noise_set = set(selected)
    name2isfault = rebuild_name2isfault(train_dir, noise_set)

    json_path = os.path.join(train_dir, "name2isfault.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(name2isfault, f, indent=2, ensure_ascii=False)

    print(f"✅ SpecificDataNoise 生成完成")
    print(f"➡ 噪声样本 {len(noise_set)} / {len(fnames)} (≈{len(noise_set)/len(fnames):.2%})")
    print(f"➡ name2isfault.json 写入：{json_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/NVNUYucw/ywt/dataset")
    ap.add_argument("--dataset", default="KMNIST")
    ap.add_argument("--noise_dataset", default="CIFAR10")
    ap.add_argument("--target_label", default="0")
    ap.add_argument("--ratio", type=float, default=0.05)
    args = ap.parse_args()

    root = args.root.rstrip("/")

    # 复制 KMNIST clean 数据
    copy_original_train_to_noise(root, args.dataset, noise_type="SpecificDataNoise")

    make_specific_data_noise(
        root=root,
        dataset=args.dataset,
        noise_dataset=args.noise_dataset,
        target_label=args.target_label,
        ratio=args.ratio
    )


if __name__ == "__main__":
    main()
