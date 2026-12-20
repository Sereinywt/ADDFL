# ADDFL KMNIST ResNet18 重新训练包

本包用于替换 KMNIST ResNet18 的历史 Clean/Adv checkpoint，不覆盖原始 checkpoint，也不修改已经通过验证的 LeNet5 normfix 模型。

## 设计

- KMNIST 原生 28×28 灰度输入。
- 使用 `ResNet18_EMNIST(stem="cifar")`：首层 3×3、stride=1、无 MaxPool，适合小尺寸图像。
- 训练与评估统一使用 `Grayscale -> ToTensor -> Normalize((0.5,), (0.5,))`。
- Clean 模型使用 clean train 的分层 90% 子集训练，10% clean validation 用于选择 checkpoint。
- Adv 模型从选出的 Clean checkpoint 独立复制，在相同图像 ID 对应的 noisy train 90% 子集上进行 PGD 对抗微调。
- Adv 的 PGD 内循环使用 eval 模式冻结 BatchNorm running statistics；每个 batch 的最终 adversarial update 才执行一次 train-mode forward。
- 测试集只在验证集选定 checkpoint 后评估，不参与训练、checkpoint 选择或质量门槛判断；质量门槛仅依据 validation。
- 默认先训练一个 Clean 模型，再为指定 noise 类型逐个训练 Adv 模型。后续 noise 类型可使用 `--skip-clean` 复用新 Clean checkpoint。

## 安装

将压缩包内容解压合并到：

`/root/autodl-tmp/ywt/ADDFL_Revision`

## 第一步：创建独立配置

```bash
cd /root/autodl-tmp/ywt/ADDFL_Revision
python scripts/create_kmnist_resnet18_config.py
```

会创建：

`config/revision_config_kmnist_resnet18_retrained.json`

原 `revision_config.json` 不会被修改。

## 第二步：先训练 RandomLabelNoise 的模型对

建议后台串行运行：

```bash
mkdir -p logs
nohup bash shell/run_02_retrain_kmnist_resnet18.sh \
  > logs/02_retrain_kmnist_resnet18_randomlabel.log 2>&1 &
echo $! > logs/02_retrain_kmnist_resnet18_randomlabel.pid
cat logs/02_retrain_kmnist_resnet18_randomlabel.pid
```

查看：

```bash
tail -f logs/02_retrain_kmnist_resnet18_randomlabel.log
```

默认配置：
- Clean: 50 epochs, Adam, lr=1e-3, weight_decay=0, cosine schedule; augmentation follows the uploaded KMNIST ResNet18 training script (RandomCrop(28, padding=2), RandomRotation(10)).
- Adv: 3 epochs, PGD-7, epsilon=0.03, alpha=0.007, SGD lr=1e-4, momentum=0.9.
- High-loss weighting: threshold=2.0, weight=0.3.
- Batch size=128, seed=42.

## 第三步：检查报告

```bash
cat outputs/diagnostics/retrained_kmnist_resnet18/summary.json
```

逐 noise 报告位于：

`outputs/diagnostics/retrained_kmnist_resnet18/<noise>_training_report.json`

只有 `quality_gate=true` 才会将新 checkpoint 注册进专用配置。该 gate 是工程 sanity check，不是论文指标。

## 第四步：严格验证

```bash
python -u scripts/verify_model_independence.py \
  --config config/revision_config_kmnist_resnet18_retrained.json \
  --dataset KMNIST \
  --model ResNet18 \
  --noise RandomLabelNoise \
  --split both \
  --device cuda:0 \
  --output outputs/verification/KMNIST/ResNet18/RandomLabelNoise/retrained/model_independence.json \
  2>&1 | tee logs/02b_verify_kmnist_resnet18.log
```

## 第五步：先运行一个 ADDFL pilot

```bash
python -u scripts/run_one.py \
  --config config/revision_config_kmnist_resnet18_retrained.json \
  --dataset KMNIST \
  --model ResNet18 \
  --noise RandomLabelNoise \
  --seed 42 \
  --distribution uniform \
  --k 5 \
  --feature-mode full \
  2>&1 | tee logs/03_pilot_kmnist_resnet18.log
```

确认结果文件存在且指标正常后，再扩展主实验矩阵。

## 后续 noise 类型

RandomLabelNoise 通过后，其他 noise 类型可以复用同一个 Clean 模型：

```bash
nohup python -u scripts/train_kmnist_resnet18_pair.py \
  --config config/revision_config_kmnist_resnet18_retrained.json \
  --noises RandomDataNoise SpecificDataNoise SpecificLabelNoise \
  --skip-clean \
  --seed 42 \
  --adv-epochs 3 \
  --batch-size 128 \
  --num-workers 4 \
  --device cuda:0 \
  > logs/02c_retrain_kmnist_resnet18_other_noises.log 2>&1 &
echo $!
```

注意：脚本会检查 noisy 目录是否包含 clean train 的全部原始文件名；若特定噪声类型改变了文件命名或样本池，脚本会停止而不是错误配对。

## 重要

1. 不要覆盖 `dataset/OriginalTrainData/KMNIST/ResNet18.pth` 或旧的 `mutmodel_others/ResNet18/model_adv.pth`。
2. 不要同时启动多个训练任务。
3. 不要在质量门槛失败时启动主实验矩阵。
4. 新的模型结构是明确的小图像 ResNet18（3×3 stem），后续 KMNIST ResNet18 的训练、验证、特征提取必须始终使用本包配置。
5. LeNet5 继续使用已通过验证的 normfix checkpoint；本包不重训 LeNet5。
