# CIFAR-10N independent rerun v2

基于用户提供的 DFauLo 复现源码与最新版 ADDFL。不会修改原工程。需要原工程 `utils/hoc.py`、`utils/augmentation.py` 及其依赖（未上传），通过 PROJECT 指向原工程。建议使用原来成功运行 DFauLo 的环境（尤其是兼容 `VAE(epochs=5, verbose=2)` 的 PyOD 版本、DeepOD、CleanLab、PyTorch、torchvision、einops、OpenCV、scikit-learn）。没有在 GPU 上完成端到端测试。

```bash
export PROJECT=/NVNUYucw/ywt/ADDFL
export LABELS=/NVNUYucw/ywt/CIFAR-10_human.pt
export OUT=/NVNUYucw/ywt/CIFAR10N_v2_runs
export CUDA_VISIBLE_DEVICES=0
mkdir -p logs
bash run_all.sh --noises aggre_label --models ResNet18 --seeds 42 --methods CleanLab DeepGini Random
# 其余方法（可使用同一 OUT，但不可重复已有方法目录）
bash run_all.sh --noises aggre_label --models ResNet18 --seeds 42 --methods DIF SimiFeat NCNV DFauLo ADDFL
# 全量实验请使用新的 OUT，或先用 --prepare-only 训练全部原始模型
```

默认 5 种噪声、ResNet18/VGG、seed42、50 epochs、Adam 0.001。原始 checkpoint 仅使用观测标签训练，每个配置共享同一原始权重；新实验目录、每方法独立子进程和独立训练图片副本、独立缓存。CIFAR-10 test 图片用于原基线内部测试，仅作为诊断（保持原实现）；不用于原始模型训练/选择。故障真值在 shared/truth.json，仅父进程评估读取。这里不是 OS 级沙箱，原工程 HOC 辅助模块仍需核查是否含额外硬编码缓存访问。

## 修改记录
- CleanLab / DeepGini / SimiFeat：原本模拟推理并读取 DFauLo 的概率；改为保存本次前向的 softmax、观测标签和路径，再执行原评分函数。保持 batch=1、SimiFeat 10 splits、21 epochs、k=10、CleanLab self_confidence 及原排序。去掉未使用 loss 计算。
- DIF：保留每类展平图像及 DeepIsolationForest 默认参数。
- NCNV：保留双网络、20 epochs、warmup=3、阈值及训练逻辑；修复 ncnv/getFeature 最后 batch 写入偏移、KNN 排除自身的全局索引；路径列表从目录构造。保留用户源码中的 NCNV 专用模型架构，而非替换成普通 ResNet18。若需逐行原版缺陷复现，可恢复相应索引行（不建议作为主结果）。
- DFauLo：直接调用 Feature_Summary 和 Iteration，不调用使用故障真值的 Manual_iteration；删除导入时自动运行的 main 代码和未使用 TensorFlow import；ResNet18 解析为 ResNet18_CIFAR，hook 选 avgpool，VGG 选 features；rm_ratio=.05、retrain_epoch=10、retrain_bs=64，保留原 softmax 后 CE 及随机 proxy 实现。VAE/KMeans/loss 子集、三个变异体与 LR 不变。
- Random：保留源码内部 seed=2023；Uncertainty：仅 VGG，保留源码 T=20 与原方差公式（即使 VGG 无 dropout，也不另加 dropout）。MSP 未列入 exp_effective.py 的实验流程；DeepState 为文本专用，因此不运行。
- SimiFeat：未初始化且仅用于诊断的 noise_or_not 改成全 False，避免随机内存作为真值；HOC 估计逻辑不改。
- ADDFL：采用上传的 final(4) 版本，关闭缓存，uniform proxy，默认 PGD/训练超参；跳过独立计时的后验导出与评估，避免使用 clean training 标签。CLI 的 RealLabelNoiseAggre 仅为原版兼容字段，真实噪声由目录和 manifest 确定。
- 原模型配置采用一致的标准化与 Adam；这不是声称官方预训练配置。VGG 参数和 hook 属于本次实验选择。用于排名的模型输入与训练时归一化一致。

## 时间与指标
summary.csv 的 wall_s 为统一主指标：子进程启动至退出，包含数据读取、方法自己的模型加载、特征生成、训练、排序及结果保存；不含复制输入、公共初始训练和统一评估。pipeline_s 为方法内部阶段时间，边界可能不同，不用于主要横向比较。ADDFL phase1_time.json 保留 PGD、微调、特征、proxy、LR 的分项；嵌套计时不可重复相加。DFauLo stages.json 记录三阶段。NCNV 原代码每轮测试等操作保留并计时。失败也记录，绝不当成成功。
PoBL10、RAUC、ROC_AUC、APFD 统一评估，CleanLab 的低质量分数取负；APFD 使用一基排名标准公式（旧 evaluation.py 用零基排名加正偏移，偏高 1/N）。检验 50000 个唯一 ID 和分数合法性。所有数值为 0~1。

注意：未验证原始辅助模块、实际依赖版本、CIFAR-10N 文件下载或全量 GPU 运行。已有实验目录不会被覆盖；失败后检查日志，移走失败方法目录再执行该方法，summary.csv 保留历史记录。请勿同时启动多个实验使用相同 OUT/GPU。若严格要求每个基线训练完全独立初始模型，本工程并非该协议；共享的是权重而不是中间输出。
