# make_specificlabel_noise_cifar10.py
# -*- coding: utf-8 -*-
import os
import json
import shutil
import argparse


def safe_mkdir(p):
    os.makedirs(p, exist_ok=True)


def copy_original_train_to_noise(root, dataset, noise_type="SpecificLabelNoise"):
    """
    把 OriginalTrainData/<dataset>/train 拷贝到 <noise_type>/<dataset>/train
    例如：OriginalTrainData/CIFAR10/train -> SpecificLabelNoise/CIFAR10/train
    """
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
    返回该类别目录下：
      - fnames: 按“文件名里的数字”升序排序的文件名列表
      - idxs:   对应的数字索引列表
    仅接受纯数字文件名，如 0.png / 00001.png / 35000.png
    """
    items = []
    for fname in os.listdir(cls_dir):
        fpath = os.path.join(cls_dir, fname)
        if not os.path.isfile(fpath):
            continue
        stem, ext = os.path.splitext(fname)
        try:
            idx = int(stem)
        except ValueError:
            continue
        items.append((idx, fname))
    items.sort(key=lambda x: x[0])
    idxs = [idx for idx, _ in items]
    fnames = [fname for _, fname in items]
    return fnames, idxs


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


def make_specific_label_noise(root, dataset, n_swap_each=250):
    """
    在 SpecificLabelNoise/<dataset>/train 上进行“0<->7 指定数量标签噪声”：

    - 从标签 0 的文件夹中，按文件名数字升序取最前面 n_swap_each 张，
      移动到标签 7 的文件夹（文件名不变，出现在 7 类“最后面”）。

    - 从标签 7 的文件夹中，按文件名数字升序取最前面 n_swap_each 张，
      移动到标签 0 的文件夹（文件名不变，出现在 0 类“最后面”）。
    """
    train_dir = os.path.join(root, "SpecificLabelNoise", dataset, "train")
    cls0 = os.path.join(train_dir, "0")
    cls7 = os.path.join(train_dir, "7")

    if not (os.path.isdir(cls0) and os.path.isdir(cls7)):
        raise FileNotFoundError("找不到 0 或 7 类目录，检查目录结构是否为 train/0, train/7 ...")

    # 取 0 类、7 类中“最前面的 n_swap_each 张”
    list0, _ = get_sorted_numeric_filenames(cls0)
    list7, _ = get_sorted_numeric_filenames(cls7)

    if len(list0) < n_swap_each or len(list7) < n_swap_each:
        raise ValueError(f"某一类样本数不足 {n_swap_each} 张：len(0)={len(list0)}, len(7)={len(list7)}")

    zero_to_seven = list0[:n_swap_each]   # 0 类最前面
    seven_to_zero = list7[:n_swap_each]   # 7 类最前面

    print(f"[INFO] 计划从 0 -> 7 互换 {len(zero_to_seven)} 张（从 0 类最前面取）")
    print(f"[INFO] 计划从 7 -> 0 互换 {len(seven_to_zero)} 张（从 7 类最前面取）")

    # 记录哪些文件是“噪声样本”（文件名唯一，所以直接用文件名即可）
    noise_fnames = set(zero_to_seven + seven_to_zero)

    # === 先处理 7 -> 0 ===
    for fname in seven_to_zero:
        src = os.path.join(cls7, fname)
        dst = os.path.join(cls0, fname)
        if not os.path.exists(src):
            print(f"[WARN] 7->0 源文件不存在: {src}")
            continue
        shutil.move(src, dst)

    # === 再处理 0 -> 7 ===
    for fname in zero_to_seven:
        src = os.path.join(cls0, fname)
        dst = os.path.join(cls7, fname)
        if not os.path.exists(src):
            print(f"[WARN] 0->7 源文件不存在: {src}")
            continue
        shutil.move(src, dst)

    # === 重新扫描一遍文件系统，构建 name2isfault ===
    name2isfault = rebuild_name2isfault(train_dir, noise_fnames)

    total = len(name2isfault)
    faults = sum(1 for v in name2isfault.values() if v == 1)

    json_path = os.path.join(train_dir, "name2isfault.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(name2isfault, f, indent=2, ensure_ascii=False)

    print(f"✅ SpecificLabelNoise 生成完成：总样本 {total}，噪声样本 {faults}（≈{faults/total:.2%}）")
    print(f"➡ name2isfault.json 写入：{json_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/NVNUYucw/ywt/dataset",
                    help="数据根目录，包含 OriginalTrainData/ 与 SpecificLabelNoise/")
    ap.add_argument("--dataset", default="KMNIST",
                    help="数据集名，默认 CIFAR10")
    ap.add_argument("--n_swap_each", type=int, default=250,
                    help="每个类别互换多少张（默认 250）")
    args = ap.parse_args()

    root = args.root.rstrip("/")

    # 1) 复制干净训练集到 SpecificLabelNoise/<dataset>/train
    noise_train_dir = copy_original_train_to_noise(root, args.dataset, noise_type="SpecificLabelNoise")
    print(f"✅ 已复制：{os.path.join(root, 'OriginalTrainData', args.dataset, 'train')}  ->  {noise_train_dir}")

    # 2) 在这份副本上做“0<->7 指定数量标签互换”
    make_specific_label_noise(root, args.dataset, n_swap_each=args.n_swap_each)


if __name__ == "__main__":
    main()
