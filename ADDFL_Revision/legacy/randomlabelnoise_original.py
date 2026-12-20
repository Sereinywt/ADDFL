# make_randomlabel_noise_copy.py
# -*- coding: utf-8 -*-
import os, json, math, random, shutil
from collections import defaultdict
from pathlib import Path
import argparse

def safe_mkdir(p):
    os.makedirs(p, exist_ok=True)

def copy_original_train_to_noise(root, dataset):
    """把 OriginalTrainData/<dataset>/train 拷贝到 RandomLabelNoise/<dataset>/train"""
    src = os.path.join(root, "OriginalTrainData", dataset, "train")
    dst = os.path.join(root, "RandomLabelNoise", dataset, "train")
    if not os.path.isdir(src):
        raise FileNotFoundError(f"原始训练集不存在: {src}")
    # 如果目标已存在，先清空（仅清空 train 目录，避免误删别处）
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)  # Python 3.8+ 可用 dirs_exist_ok=True；此处先删后拷贝更稳
    return dst

def load_classes(root, dataset):
    class_json = os.path.join(root, f"{dataset.lower()}_classes.json")
    if not os.path.exists(class_json):
        # 兼容大小写或手写命名
        alt = os.path.join(root, f"{dataset}_classes.json")
        class_json = alt if os.path.exists(alt) else class_json
    with open(class_json, "r", encoding="utf-8") as f:
        classes = json.load(f)   # 形如 {"0":0, "1":1, ...}
    return classes, class_json

def gen_randomlabel_noise_blockwise(
    data_path: str,
    classes: dict,
    fault_ratio: float,
    json_save_path: str,
    seed: int = 1216,
    rename_moved: bool = False,
):
    """
    规则：对每个类别，取“前缀比例”的样本块(按文件名排序、可复现)，
    把该块**均匀分配**到其余类别；目标目录内为避免重名并便于按源类 0..9 顺序查看，
    统一重命名为 moved_<src>_<序号>__<原名>
    """
    random.seed(seed)
    # 用 classes 的编号排序，确保 0..9 顺序与 json 对齐
    class_names = sorted(classes.keys(), key=lambda c: classes[c])

    # 列出每类文件（按文件名排序，确保“前缀”稳定）
    per_class_files = {}
    for c in class_names:
        cdir = os.path.join(data_path, c)
        if not os.path.isdir(cdir):
            raise FileNotFoundError(f"类别目录不存在：{cdir}")
        files = sorted([f for f in os.listdir(cdir) if os.path.isfile(os.path.join(cdir, f))])
        if len(files) == 0:
            raise RuntimeError(f"类别 {c} 为空：{cdir}")
        per_class_files[c] = files

    # 每类要移走的数量（至少 1）
    k_per_class = {c: max(1, int(len(per_class_files[c]) * fault_ratio)) for c in class_names}

    # 生成搬运计划：均匀分配到其余类
    move_plan = []  # (src, fname, dst)
    for src in class_names:
        prefix = per_class_files[src][:k_per_class[src]]
        others = [c for c in class_names if c != src]
        q, r = divmod(len(prefix), len(others))
        idx = 0
        for j, dst in enumerate(others):
            take = q + (1 if j < r else 0)
            for _ in range(take):
                move_plan.append((src, prefix[idx], dst))
                idx += 1

    # 初始化 name2isfault：用 “真实文件名（原始 fname）” 作键
    name2isfault = {}
    for c in class_names:
        for fname in per_class_files[c]:
            name2isfault[fname] = 0

    moved_count = defaultdict(int)

    for src, fname, dst in move_plan:
        src_p = os.path.join(data_path, src, fname)
        if not os.path.exists(src_p):
            # 极少见：若前面被手动改动导致不存在，跳过
            continue

        # 让“移入文件”在排序时自然分组（moved_0_..., moved_1_...）
        if rename_moved:
            moved_count[(dst, src)] += 1
            new_fname = f"moved_{src}_{moved_count[(dst, src)]:06d}__{fname}"
        else:
            new_fname = fname

        dst_p = os.path.join(data_path, dst, new_fname)

        # 强制唯一：如发现重名直接报错，避免 __dup 破坏“真实文件名”一致性
        assert not os.path.exists(dst_p), (
            f"检测到重复文件名：{dst_p}。请确认全局文件名唯一性，"
            f"或把 rename_moved=True 开启以避免冲突。"
        )

        shutil.move(src_p, dst_p)
        name2isfault[fname] = 1          # 被搬动为噪声样本（以原始文件名为键）

    # 保存 JSON
    with open(json_save_path, "w", encoding="utf-8") as f:
        json.dump(name2isfault, f, indent=2, ensure_ascii=False)

    # 统计
    total = sum(len(v) for v in per_class_files.values())
    faults = sum(1 for v in name2isfault.values() if v == 1)
    print(f"✅ 加噪完成：总样本 {total}，故障样本 {faults}（≈{faults/total:.2%}）")
    print(f"➡ name2isfault.json 写入：{json_save_path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/NVNUYucw/ywt/dataset",
                    help="数据根目录，包含 OriginalTrainData/ 与 RandomLabelNoise/")
    ap.add_argument("--dataset", required=True,
                    help="数据集名，如 MNIST / KMNIST / FASHION / EMNIST / CIFAR10 / AGNEWS / MTFL(不适用)")
    ap.add_argument("--ratio", type=float, default=0.05,
                    help="每类前缀比例（0~1），如 0.05")
    ap.add_argument("--seed", type=int, default=1216)
    args = ap.parse_args()

    root = args.root.rstrip("/")

    # 1) 复制一份到 RandomLabelNoise/<dataset>/train
    noise_train_dir = copy_original_train_to_noise(root, args.dataset)
    print(f"✅ 已复制：{os.path.join(root, 'OriginalTrainData', args.dataset, 'train')}  ->  {noise_train_dir}")

    # 2) 读取类别定义
    classes, class_json_path = load_classes(root, args.dataset)
    print(f"✅ 使用类别文件：{class_json_path}")

    # 3) 在“噪声副本”上做随机标签噪声
    json_save_path = os.path.join(root, "RandomLabelNoise", args.dataset, "train", "name2isfault.json")
    gen_randomlabel_noise_blockwise(
        data_path=noise_train_dir,
        classes=classes,
        fault_ratio=args.ratio,
        json_save_path=json_save_path,
        seed=args.seed,
        rename_moved=False
    )

if __name__ == "__main__":
    main()
