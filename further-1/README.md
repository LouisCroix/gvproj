# Further-1 · 自适应释放与重建误差

## Colab 启动

1. 将 **further_1.zip** 上传到 MyDrive 根目录，确保 MyDrive/PIE-Bench 下直接有 mapping_file.json、annotation_images。无需上传旧 ZIP 或旧实验输出。
2. 在 Colab 打开 **further_1_colab.ipynb**，选择 T4 或更快 GPU。沿用上轮成功的 Python 3.13 环境和 Transformers 4.51.3。保留 Colab 自带的 PyTorch 和 torchvision。
3. 可在第一格修改路径。依次运行全部单元，结果写入 MyDrive/p2p_further_1。首次运行需要网络下载模型。若访问受限，请在环境中配置有权限的 HF_TOKEN。
4. 每次从首格启动有 165 分钟，包含解压、安装、模型下载、编辑和评测。生成阶段给评测预留剩余时间的 32%，最多 32.5 分钟。监督进程到时终止子进程。退出码 124 表示预算用完，保留已写入的结果。重新启动同一环境、相同代码和目录可续跑，每次重新获得预算。避免同时启动两个实例。换 GPU 型号、依赖版本、代码或数据后请另选输出目录。
5. 查看 launch.json 和 coverage.json。完整运行应为 597 项全部完成。若超时中断，以各方法的 run.json 及续跑汇总为准。盲评图只在完成指标且还剩 60 秒以上时生成。

## 实验设计

冻结 SD1.4、30 步 DDIM、512×512、编辑 CFG 7.5、反演 CFG 1、τ=0.4、原始 self-attention 日程，禁用 LocalBlend。每张图仅反演一次，同一初始 latent 用于对应全部方法。PIE 掩码只参与评价。prior.json 仅记录旧实验的样本编号及标注校验值。

- **主比较**为 remaining 组中 release 相对 plateau 的 CLIP Edit 配对变化，背景 LPIPS 相对恶化不超过 5% 作为探索性门槛。结构距离和 CLIP Direction 用于补充解释。该组排除上一轮 18 张图，包含 129 张，曾出现在中期全量结果中，不能当作完全独立的外部测试集。
- **全量**为 147 张 × 3 方法。all 包含 remaining，两个组不能相加。P2P 前 12 步权重为 1。plateau 前 8 步为 1，随后 8 步余弦下降，累计为 12。release 前 8 步为 1，衰减长度 L = clip(round(8 + 20 × (0.70 − s)), 4, 12)，s 为变更词的 SD 文本余弦距离。中心值参考上轮语义距离，系数及范围是本轮预设。语义变化越大越早释放，无需类别标签。衰减第 j 步使用 (1+cos(πj/(L+1)))/2，j 从 1 到 L，此后归零。累计注入量为 8 + L/2。
- **Mapper** 为所有 14 张变长图增加 plateau_offset 和 release_offset。两者都重建 token 替换块、平移后缀并对齐 EOS。只有这两种方法启用修正。其余方法保留历史映射，避免混淆变量。
- **小样本消融**在 remaining 中按原顺序取物体 5、姿态 4、颜色 4、材质 3 张，每张增加下表的 8 种方法。16 张是 129 张的子集。总量为 441 + 28 + 128 = 597。

| 方法 | 改动 |
|---|---|
| gain | 保持初始 8 步，余弦衰减段乘 clip(1−0.5s−0.5前步 JS EMA, 0.2, 1) |
| shuffled | 循环使用同类别下一张图的 release 曲线。观察 donor 及曲线是否恰好相同 |
| mass12 | 将 L 取到最近的偶数，平台长改为 12−L/2，累计量保持 12。仅窗口形状变化 |
| plateau_corrected、release_corrected | 各自加入共享的 DDIM 轨迹残差校正 |
| soft_adaptive | 上一轮原始自适应方法，作为以下两组对照 |
| keep_edit_mass | 优先保留编辑词总量，调整剩余词使每行和为 1 |
| weak_spatial | 在 soft_adaptive 上将弱背景回拉限制在零起算第 8–15 步，强度 0.05，上轮为 0.25、6–23 步 |

**轨迹校正**沿用同一次反演，缓存 31 个 latent。每步去噪后计算相应反演轨迹上的目标状态减去源分支预测，将这个残差同步加给源和编辑分支。当前步的两个分支差值保持不变，后续去噪输入随之改变。最后源分支被强制回到 VAE 编码，因此其重建分数只能确认校正是否工作。判断收益需看编辑图相对原图的背景和语义指标，尤其要防止削弱编辑。

## 阅读输出

- plan.json、protocol.json 固化方法、样本、代码和环境。inversions 下存反演路径。runs/ID/方法 下有 edit.png、source.png 和 run.json，含逐步权重、JS、残差及指标。原始输出以本轮目录为准。
- raw_metrics.csv 逐图数据。summary.csv、categories.csv 按 group 分开汇总。比较时只用同组方法。paired.csv 为方法减参照的配对差值，含 2000 次类别分层 bootstrap 区间、中位数、胜场、去掉最有利两例的均值和极端样本编号。mapper_interaction 和 correction_interaction 分别表示修正对 release 的增益减去修正对 plateau 的增益。区间未做多重比较校正。
- screen.csv 为完成后的初筛结果。blind/ 下是源图和随机左右的两种编辑结果及评分表，blind_key.csv 另存密钥。小样本及盲评只作辅助。
- 仅有 CPU 时在 further-1 内执行以下命令。测试需要 pytest，打包需要 nbformat。ZIP 仅含本目录运行所需文件，排除结果、数据和权重。

    python run.py --prepare-only --data-root ../PIE-Bench --output-dir results/preflight
    python -m pytest checks.py -q
    python build.py

本地 CUDA 命令

    python run.py --data-root ../PIE-Bench --output-dir results/further_1 --minutes 165

