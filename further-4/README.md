# Further-4 · 冻结方法的最终全量评测

## Colab

1. 上传 further_4.zip 至 MyDrive 根目录。MyDrive/PIE-Bench 下直接放 mapping_file.json 和 annotation_images。保留可选的 MyDrive/p2p_further_1、MyDrive/p2p_further_3。支持这两个历史文件夹内有一层同名子目录。
2. 打开 further_4_colab.ipynb，选择 T4 或更快 GPU，建议沿用此前 Python 3.13 的环境。按顺序运行全部单元。默认结果写入 MyDrive/p2p_further_4。首次下载依赖及模型需要网络。
3. 挂载并确认路径后开始单次 200 分钟计时，含安装及评测。生成阶段最多预留 35 分钟给指标。退出码 124 表示本次预算用完。保持同一运行环境和输出目录重新执行全部单元可续跑，新一次启动重新计时。避免并发写同一目录。
4. 检查 coverage.json 中 planned、generated、scored 是否均为 588，pending 应为空。复用数见 reuse.json。只有完整时才输出 final_comparisons.csv。输出目录与旧代码独立，不要把旧输出目录当作新目录使用。

## 固定协议

SD 1.4、512²、30 步 DDIM、反演 CFG 1、编辑 CFG 7.5、τ=0.4、原始映射器。每图四个方法共享同一反演。p2p 为原始基线，soft_adaptive 为项目基线，corr025 和 corr05 在 soft_adaptive 基础上每步分别使用 0.025 和 0.05 的同步轨迹残差。无开发集调参、自动排名或重新选择方法。

冻结原 147 张测试图片 ID 和 SHA256。按前次规则校验数据，4 张开发图不生成。先处理 validation83，再补 screen64。两个组互斥。以下组别只用于统计，不重复生成。

| 组别 | 样本量 | 对象 / 姿态 / 颜色 / 材质 | 用途 |
|---|---:|---|---|
| validation83 | 83 | 54 / 9 / 20 / 0 | 本轮主要验证，未用于弱校正筛选 |
| all147 | 147 | 78 / 25 / 38 / 6 | 和中期报告同样本的整体表现 |
| screen64 | 64 | 24 / 16 / 18 / 6 | 历史筛选样本 |
| sensitivity70 | 70 | 见 categories.csv | validation83 再排除更早的两批消融图 |

所有图都曾用于调度评测，不能视为外部独立测试。单独说明 validation83 无材质图，类别等权平均只包含该组实际存在的类别。

## 复用与统计

只读取经过核对的历史协议及记录。需环境、指标协议、模型、数据、轨迹和图像校验一致。筛选集从 Further-3 复用四种方法共 256 条，验证集从 Further-1 复用 83 条 p2p。旧记录缺失或不匹配时重跑对应任务。最大复用 339 条，最少新增 249 条。raw_metrics.csv 的 origin 记录来源，seconds 可能为历史运行时间，实际本次耗时见 launch.json。

summary.csv 与 categories.csv 为均值，paired.csv 列出四组的六种配对比较。final_comparisons.csv 汇总 CLIP Edit、背景 LPIPS、结构距离。delta 为方法减参照，pct 为均值相对参照的百分比变化，LPIPS 和结构距离为负代表改善。low/high 和 pct_low/pct_high 分别为原始差值、相对变化的类别分层配对 bootstrap 95% 区间，重复 2000 次。编辑对齐提高与背景保持改善分开解读。区间跨零不能证明非劣效，未进行多重校正。cases_*.csv、categories_*.csv 提供个例与分类的两项同时改善数量。

## 人工盲评

指标完成且时间允许时生成 blind/。每行对应一张三联图，从左到右为输入、A、B。三种方法分别和 P2P 比较，完整共 441 对。按目标达成、背景保持、伪影更少分别在 scores.csv 的 semantic、background、artifacts 中填写 A、B 或 tie。保留 code，未评可留空。评分结束前不要查看 blind_key.csv。重新运行最后一个 Notebook 单元生成 blind_summary.csv，按方法相对 P2P 的胜平负统计。预算不足时可能只有部分材料，重启可补齐。

## 本地命令

在 further-4 下使用 gvproj 环境。测试需 pytest，打包需 nbformat。

    python run.py --prepare-only --data-root ../PIE-Bench --output-dir results/preflight
    python -m pytest checks.py -q
    python build.py
    python run.py --data-root ../PIE-Bench --output-dir results/further_4 --minutes 200
    python review_scores.py results/further_4

