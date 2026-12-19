# Further-3 · 弱轨迹校正筛选

## 在 Colab 上启动

1. 上传本目录的 further_3.zip 到 MyDrive 根目录。保留 MyDrive/PIE-Bench 和可选的 MyDrive/p2p_further_2。旧结果目录下应直接有 protocol.json、selection、inversions 和 runs。
2. 打开 further_3_colab.ipynb，选择 T4 或更快的 GPU，按顺序执行全部单元。默认输出 MyDrive/p2p_further_3，勿同时运行两个实例。挂载并确认路径后开始单次 200 分钟计时，包含安装、下载和评测。退出码 124 表示预算暂停，保持相同环境、目录和代码重新运行可续跑，每次重启重新计时。
3. 检查 coverage.json。全部 832 条记录完成后读取 finalists.json 和 ranking.csv。若预算中断，缺失或不完整结果不得用于筛选。盲评图只有在时间允许时生成，左右两张分别对应候选或 P2P。评分表供事后人工核查。

## 设计

沿用 Further-2 全部 64 张及类别内随机顺序（对象 24、姿态 16、颜色 18、材质 6）。这些图已用于方法探索。两条分支分别为 Soft Adaptive 和 Keep Edit Mass，λ 取 0、0.025、0.05、0.10、0.15、0.25。额外保留 Original P2P，共 13 组。corr025 表示 0.025，corr25 表示 0.25。沿用 SD1.4、30 步、CFG 7.5、反演 CFG 1 和 τ=0.4。全程对源和目标分支同步施加 λ 倍的当前源轨迹误差。λ=0 时不施加校正。

旧实验协议摘要、环境、模型、样本和图像校验一致时，程序从同级 p2p_further_2 复制通过校验的反演轨迹及 P2P、Soft Adaptive、Keep Edit Mass、corr25 结果。只读旧目录，最多复用 256 条，新跑 576 条。若不匹配则重新计算，查看 reuse.json。按图片完成配对，全部方法共享该图初始 latent。

## 预先固定的入选规则

P2P 和 Soft Adaptive 是全量对照，不占 2–4 个候选名额。对 10 个非零 λ 方案比较相对于 P2P 的均值比。Keep Edit Mass 单独保留作消融。CLIP Edit 相对变化至少 −1%，背景 LPIPS 降幅至少 30% 为双目标。43 张子集排除前两次专项消融图，不含材质，属于稳健性检查，不能视为独立测试集。

- confirmed_screen 表示 64 张和 43 张均达双目标。all_only 表示仅 64 张达标。exploratory 表示 64 张未达标。
- 按上述三档排序。未达标时先比较距门槛的归一化缺口之和，即 CLIP 不足的百分点除以 1，加背景降幅不足的百分点除以 30。档位和缺口相同时依次优先背景降幅、CLIP 增幅、方法名。
- 前两名进入复核，即使需要探索性补位。仅从双组达标的候选中增加第 3、4 名，要求与每个已选方案的背景降幅相差至少 3 个百分点或 CLIP 相对变化相差至少 0.25 个百分点。筛选是探索性决策，不等于通过非劣效性或显著性检验。
- paired.csv 给出 2000 次按类别分层的配对 bootstrap 区间及去掉最优两例的敏感性。各强度交互项为该强度下 Keep 减普通校正的增益，再减 λ=0 时 Keep 相对 Soft Adaptive 的增益。CLIP 越高、LPIPS 越低越好。
- 全量评测应按 finalists.json 中的 methods 和 controls 固定方法，不再用全量结果调参。对原 147 张中未参与本轮的 83 张单独报告，并说明历史实验重叠。此入口只执行筛选阶段。

## 本地校验

在 further-3 目录执行。测试需要 pytest，打包需要 nbformat。

    python run.py --prepare-only --data-root ../PIE-Bench --output-dir results/preflight
    python -m pytest checks.py -q
    python build.py

