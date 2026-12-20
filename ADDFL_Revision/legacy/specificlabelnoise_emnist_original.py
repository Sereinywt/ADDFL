# make_specificlabel_noise_emnist_ratio.py
# -*- coding: utf-8 -*-
import os
import json
import shutil
import argparse

def safe_mkdir(p):
    os.makedirs(p, exist_ok=True)

def copy_original_train_to_noise(root, dataset, noise_type="SpecificLabelNoise"):
    src = os.path.join(root, "OriginalTrainData", dataset, "train")
    dst_root = os.path.join(root, noise_type, dataset)
    dst = os.path.join(dst_root, "train")

    if not os.path.isdir(src):
        raise FileNotFoundError(f"原始训练集不存在: {src}")

    # 如果目标已存在，先删掉 train 再重建
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    safe_mkdir(dst_root)
    shutil.copytree(src, dst)
    return dst

def get_sorted_numeric_filenames(cls_dir):
    """
    优先按文件名中的数字部分排序并返回文件名列表。
    若目录下没有可解析为数字的文件名（异常情况），则退回到字典序排序。
    """
    items = []
    for fname in os.listdir(cls_dir):
        fpath = os.path.join(cls_dir, fname)
        if not os.path.isfile(fpath):
            continue
        stem, _ = os.path.splitext(fname)
        try:
            idx = int(stem)
            items.append((idx, fname))
        except ValueError:
            # skip for now; we'll fallback later
            pass

    if items:
        items.sort(key=lambda x: x[0])
        fnames = [fname for _, fname in items]
        return fnames

    # fallback: 文件名非纯数字时使用字典序
    fnames = sorted([f for f in os.listdir(cls_dir) if os.path.isfile(os.path.join(cls_dir, f))])
    return fnames

def rebuild_name2isfault(train_dir, noise_fnames_set):
    """
    在所有类别子目录下重新扫描文件系统，构建 name2isfault：
      - 只记录当前真实存在的文件
      - key 是纯文件名（与后续 eval 保持一致）
      - 如果文件名在 noise_fnames_set 中，则标记为 1
    """
    name2isfault = {}
    for c in os.listdir(train_dir):
        cdir = os.path.join(train_dir, c)
        if not os.path.isdir(cdir):
            continue
        for fname in os.listdir(cdir):
            fpath = os.path.join(cdir, fname)
            if not os.path.isfile(fpath):
                continue
            name2isfault[fname] = 1 if fname in noise_fnames_set else 0
    return name2isfault

def make_specific_label_noise_ratio(root, dataset, label_a, label_b, ratio):
    """
    在 SpecificLabelNoise/<dataset>/train 上进行“label_a <-> label_b 指定比例标签噪声”。
    label_a / label_b 是目录名（对 EMNIST 例如 'Aa','Hh'）。
    ratio 表示每类要互换的比例（0~1）。
    """
    if not (0.0 < ratio < 1.0):
        raise ValueError("ratio 必须在 (0,1) 之间，例如 0.05 表示 5%")

    train_dir = os.path.join(root, "SpecificLabelNoise", dataset, "train")
    cls_a = os.path.join(train_dir, str(label_a))
    cls_b = os.path.join(train_dir, str(label_b))

    if not (os.path.isdir(cls_a) and os.path.isdir(cls_b)):
        raise FileNotFoundError(f"找不到类别目录: {cls_a} 或 {cls_b}，检查目录结构是否为 train/<class_name> ...")

    # 列出并排序文件
    list_a = get_sorted_numeric_filenames(cls_a)
    list_b = get_sorted_numeric_filenames(cls_b)

    # 根据比例算数量
    n_a = len(list_a)
    n_b = len(list_b)
    n_swap_each = max(1, int(min(n_a, n_b) * ratio))  # 取两类中最小类的比例，保证互换对称且存在
    # 你也可以选择分别按各自类的比例：int(n_a*ratio), int(n_b*ratio)。此处使用对称方式更稳健。

    if n_a < 1 or n_b < 1:
        raise ValueError(f"某一类样本数为 0：len({label_a})={n_a}, len({label_b})={n_b}")

    if len(list_a) < n_swap_each or len(list_b) < n_swap_each:
        raise ValueError(f"某一类样本数不足 {n_swap_each} 张：len({label_a})={len(list_a)}, len({label_b})={len(list_b)}")

    a_to_b = list_a[:n_swap_each]
    b_to_a = list_b[:n_swap_each]

    print(f"[INFO] 类 {label_a} 总样本 {n_a}，类 {label_b} 总样本 {n_b}")
    print(f"[INFO] 计划从 {label_a} -> {label_b} 互换 {len(a_to_b)} 张（约 {ratio*100:.2f}%）")
    print(f"[INFO] 计划从 {label_b} -> {label_a} 互换 {len(b_to_a)} 张（约 {ratio*100:.2f}%）")

    # 记录哪些文件是“噪声样本”（文件名唯一，所以直接用文件名即可）
    noise_fnames = set(a_to_b + b_to_a)

    # === 先处理 b -> a ===
    for fname in b_to_a:
        src = os.path.join(cls_b, fname)
        dst = os.path.join(cls_a, fname)
        if not os.path.exists(src):
            print(f"[WARN] {label_b}->{label_a} 源文件不存在: {src}")
            continue
        shutil.move(src, dst)

    # === 再处理 a -> b ===
    for fname in a_to_b:
        src = os.path.join(cls_a, fname)
        dst = os.path.join(cls_b, fname)
        if not os.path.exists(src):
            print(f"[WARN] {label_a}->{label_b} 源文件不存在: {src}")
            continue
        shutil.move(src, dst)

    # === 重新扫描一遍文件系统，构建 name2isfault ===
    name2isfault = rebuild_name2isfault(train_dir, noise_fnames)

    total = len(name2isfault)
    faults = sum(1 for v in name2isfault.values() if v == 1)

    json_path = os.path.join(train_dir, "name2isfault.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(name2isfault, f, indent=2, ensure_ascii=False)

    print(f"✅ SpecificLabelNoise({dataset}) 生成完成：总样本 {total}，噪声样本 {faults}（≈{faults/total:.2%}）")
    print(f"➡ name2isfault.json 写入：{json_path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/NVNUYucw/ywt/dataset",
                    help="数据根目录，包含 OriginalTrainData/ 与 SpecificLabelNoise/")
    ap.add_argument("--dataset", default="EMNIST",
                    help="数据集名，默认 EMNIST")
    ap.add_argument("--ratio", type=float, default=0.05,
                    help="每类互换的比例（0~1），例如 0.05 表示 5%")
    ap.add_argument("--label_a", default="Aa", help="第一个类别名（例如 Aa）")
    ap.add_argument("--label_b", default="Hh", help="第二个类别名（例如 Hh）")
    args = ap.parse_args()

    root = args.root.rstrip("/")

    # 1) 复制干净训练集到 SpecificLabelNoise/<dataset>/train
    noise_train_dir = copy_original_train_to_noise(root, args.dataset, noise_type="SpecificLabelNoise")
    print(f"✅ 已复制：{os.path.join(root, 'OriginalTrainData', args.dataset, 'train')}  ->  {noise_train_dir}")

    # 2) 在这份副本上做互换（按比例）
    make_specific_label_noise_ratio(root, args.dataset, label_a=args.label_a, label_b=args.label_b, ratio=args.ratio)

if __name__ == "__main__":
    main()
