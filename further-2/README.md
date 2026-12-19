# Further-2 · 轨迹校正与 Keep Edit Mass

## Colab 运行

1. 上传本目录的 **further_2.zip** 到 MyDrive 根目录，保留已有的 MyDrive/PIE-Bench/mapping_file.json 和 annotation_images/。不需要前两轮代码及结果。
2. 用 Colab 打开 **further_2_colab.ipynb**，选择 T4 或更快的 GPU，使用 Python 3.13。首个代码格可以调整路径。安装沿用前次的 Transformers 4.51.3，保留 Colab 自带 PyTorch 和 torchvision。首次访问需要联网下载模型，若仓库要求认证则在运行环境中提供有权限的 HF_TOKEN。
3. 依次运行全部单元。结果写到 MyDrive/p2p_further_2。Drive 挂载和路径确认后开始计时。单次总预算 200 分钟，包含安装、下载、编辑和评测。向下取整剩余分钟数，生成阶段给评测保留最多 35 分钟。到时父进程会终止工作进程。实际完成度依赖 GPU、网络和 Drive 速度。
4. 查看 launch.json 和 coverage.json，正常完成时 planned、generated、scored 均为 768。退出码 124 表示预算暂停。中断后在相同代码、运行环境和路径下重跑可复用已写盘的图像、反演和分项指标。重新运行第一格会获得一次新的 200 分钟预算，不会自动续时。不可同时向一个目录启动两个实例。

## 样本和共享配置

使用前两轮相同的四类 PIE-Bench 筛选协议、原始 Mapper 和 split_seed=2026，排除开发样本。在原 147 张测试图内，每类按 ID 排序，以类别独立的固定种子 20261217 抽取对象 24、姿态 16、颜色 18、材质 6（全部合格材质）。按类别配额交错执行，每张图连续运行 12 个配置，先完成整组配对。样本 ID 见 plan.json。prior.json 只含上轮标识及标注校验值。

all 为全部 64 张，outside_probes 为排除首轮 18 张及后续 16 张专项实验中重合样本后的 43 张（对象 21、姿态 10、颜色 12、材质 0）。这两组有重叠。此前全量调度实验已涵盖这些图片，不能当作独立外部测试集。

SD1.4、512×512、30 步 DDIM、τ=0.4、反演 CFG 1、生成 CFG 7.5。每张图缓存一条 31 状态的反演轨迹。标注掩码仅用于评测。除 p2p 外，全部采用原 Soft Adaptive 时间权重。Keep Edit Mass 保留编辑词注意力分量，缩放其余词使行和为 1，仅在无法分配时改用整行归一化。

| 组 | 代码名 | 校正 |
|---|---|---|
| 1 | p2p | 原始二值调度，不校正 |
| 2 | soft_adaptive | 软自适应基线，不校正 |
| 3 | keep_edit_mass | 保留编辑词质量，不校正 |
| 4–7 | corr25、corr50、corr75、corr100 | 全图全程，强度依次为 0.25、0.50、0.75、1.00 |
| 8 | spatial | 全程，强度 1−M |
| 9 | late | 仅后 15 步，强度 1 |
| 10 | spatial_late | 仅后 15 步，强度 1−M |
| 11 | keep_corr50 | Keep Edit Mass + 0.50 |
| 12 | keep_spatial_late | Keep Edit Mass + 后 15 步空间校正 |

每步去噪后，计算反演轨迹对应状态减源分支预测的残差，将同一加权残差同时加到两个分支，保持当前步编辑差向量。弱校正系数作用于每步的当前残差，不等于最终图像的混合比例。空间校正从 16²、32² 注入前的源和目标编辑词热图生成软掩码 M。各图按 P95 缩放，跨层平均后取源和目标并集，EMA 衰减 0.8，随后扩张、平滑。γ 固定为 1。缺失或低对比度时跳过该步校正。late 在从 0 开始的第 15–29 步启用，组合组从第 0 步起累计热图统计。corr100 的源重建被强制对齐 VAE 编码，应按最终编辑图相对原图的指标判断效果。

## 分析方法

| 2×3 设计 | 无校正 | 全程 0.5 | 空间与时间 |
|---|---|---|---|
| Soft Adaptive | A | B | C |
| Keep Edit Mass | D | E | F |

逐图计算 partial_interaction = (E−B)−(D−A)，spatiotemporal_interaction = (F−C)−(D−A)。gate_interaction = (spatial_late−late)−(spatial−corr100)。CLIP Edit 正向、背景 LPIPS 负向代表有利的交互。先看 F 对 C、E 对 B，再看组合相对 A 与原始 P2P 的实际代价。不要仅凭重建图的提升或单项排名选择方案。

- summary.csv、categories.csv 给出组均值与分类均值。raw_metrics.csv 包括每张图的七项指标、CLIP 方向差、重建指标、实际校正强度、掩码跳过数等。
- paired.csv 逐对照和交互项给出均值、中位数、胜平数、去掉最大两个收益后的均值及类别分层 2000 次 bootstrap 区间。区间未经多重比较校正。screen.csv 按 CLIP Edit 上升且背景 LPIPS 相对恶化不超过 5% 做探索性筛选。
- case_deltas.csv 和 category_deltas.csv 保存逐图、逐类的差值和两项同时改善的数量。runs/ID/方法/ 下有 edit.png、source.png、run.json 和可用的平均热图 mask.png。
- 在指标完成且时间充足时才导出 blind/，包括原图、左右随机对照和评分表，密钥在 blind_key.csv。盲评材料可能只覆盖部分样本。

## 本地命令

在 further-2 目录内执行。测试需要 pytest，重新打包需要 nbformat。

    python run.py --prepare-only --data-root ../PIE-Bench --output-dir results/preflight
    python -m pytest checks.py -q
    python build.py

有 CUDA 环境时也可直接启动

    python run.py --data-root ../PIE-Bench --output-dir results/further_2 --minutes 200

