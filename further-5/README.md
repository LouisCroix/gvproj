# Further-5 · Adaptive 是否必要

在相同校正强度下，仅切换编辑词的注意力调度。沿用 SD 1.4、30 步 DDIM、反演 CFG 1、编辑 CFG 7.5、τ=0.4、原始映射器。每图共用反演轨迹，校正对源和目标同步施加。没有重新调参。

| λ | 原始 P2P 调度 | Soft Adaptive 调度 |
|---|---|---|
| 0 | p2p | soft_adaptive |
| 0.025 | p2p_corr025（新增） | corr025 |
| 0.05 | p2p_corr05（新增） | corr05 |

## Colab 启动

1. 将 further_5.zip 放到 MyDrive 根目录。保留 MyDrive/PIE-Bench 下的 mapping_file.json 和 annotation_images，以及解压后的 MyDrive/p2p_further_4。支持多套一层同名目录。无需上传历史代码或单独上传 CSV。
2. 打开 further_5_colab.ipynb，尽量沿用上一轮 Tesla T4 和 Python 3.13 环境，按顺序运行全部单元。评测写到新的 MyDrive/p2p_further_5。历史目录只读。
3. 观察 Reused 日志。协议、运行环境、文件校验和均一致时导入 588 条，新增 294 条。历史文件缺失或不兼容时会补跑，完全不复用时需生成 882 条。不要并发运行。每次预算 200 分钟，含安装，退出码 124 时保持相同代码、输出目录和运行环境重跑全部单元续接。预算不保证单次完成。
4. 检查 launch.json 的状态为 complete，coverage.json 中 planned、generated、scored 均为 882，pending 为空。复用量见 reuse.json。历史 seconds 不能当成本次耗时。

## 结果解读

优先看 adaptive_effects.csv 中 validation83，再看 all147。screen64 是历史筛选集，sensitivity70 是 83 张中排除更早专项消融图片的子集。所有图片都曾参与调度评测，83 张未参与弱校正筛选且不含材质图。四组有重叠，不可相加。

- 三组直接配对按上表右列减左列。CLIP Edit 为正代表对齐改善，背景 LPIPS 和结构距离为负代表保持改善。pct 是相对左列均值的百分比变化，仅对 CLIP Edit 和背景 LPIPS 计算。
- interaction025 和 interaction05 为对应强度下的 Adaptive 效应减去 λ=0 时的 Adaptive 效应，逐图计算后求均值。只报告原始量纲。交互项支持判断校正是否改变了 Adaptive 的作用，单独不能证明 Adaptive 必要。
- low、high 为按类别分层的 2,000 次配对 bootstrap 95% 区间，未做多重校正。若同强度下开启 Adaptive 稳定改善编辑对齐，同时背景保持没有实质损失，则支持保留。区间跨零时不能证明两种调度等效。结合逐图差值和盲评判断。
- raw_metrics.csv 包含 adaptive、strength 和 origin。summary.csv、categories.csv 给出均值，paired.csv 列出所有预设比较，final_comparisons.csv 保留三项主要指标。cases_*.csv 和 categories_*.csv 提供逐图差值和分类型结果。

## 可选盲评

时间足够时生成 blind/ 下的 441 对同强度对照。每张从左至右为输入、A、B。在 scores.csv 的 semantic、background、artifacts 中分别为目标达成、背景保持、伪影更少填写 A、B 或 tie，未评留空。评分前不要看 blind_key.csv。重跑末单元得到 blind_summary.csv，胜负以开启 Adaptive 为准。若材料未生成完，原目录重跑可补齐。

## 本地验证

在 further-5 下使用 gvproj 环境执行

    python -m pytest checks.py -q
    python run.py --prepare-only --data-root ../PIE-Bench --output-dir results/preflight
    python build.py

本地正式运行时，将输出目录指定到历史 p2p_further_4 的同级新目录 p2p_further_5。
