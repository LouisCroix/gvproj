# PIE-Bench 小规模消融实验

## 启动

Colab 选择 Python 3.12、T4 或更快的 GPU。把项目中的 adaptive_p2p_colab_bundle.zip 上传到 MyDrive 根目录，确保 MyDrive/PIE-Bench 下直接有 mapping_file.json 和 annotation_images。打开 pilot_colab.ipynb，按顺序运行全部单元。首格可改路径。新入口在子进程安装依赖、加载模型，不需要运行旧 notebook。若模型仓库需要授权，先在运行环境配置有权限的 HF_TOKEN。首次下载需要网络。

本地有 CUDA 时，使用已配好对应 CUDA 版 PyTorch、torchvision 和 requirements-adaptive.txt 的 Python 环境，在项目根目录运行

    python run_pilot.py --data-root PIE-Bench --output-dir results/p2p_pilot --minutes 165

不下载模型的 CPU 预检

    python run_pilot.py --prepare-only --data-root PIE-Bench --output-dir results/p2p_pilot

离线测试和重新打包

    python -m pytest tests -q
    python scripts/build_colab_notebook.py

默认每次启动 165 分钟，命令行最多 175 分钟。Colab 从挂载并确认路径后开始，包含解压、安装和运行。CLI 从启动程序计时，包含模型下载、反演、编辑与指标。生成阶段最多预留 25 分钟给评测，接近截止时间时停止提交新任务。父进程到时终止子进程。退出码 124 表示时间不足，0 表示预检成功或所有计划编辑及评测完成。网络、硬件和 Drive 速度会影响覆盖率。重启同一命令会重新分配单次预算，复用同一环境、数据、代码和目录中已保存的结果。更换 GPU 型号、版本或数据时另选输出目录。不要同时向同一目录运行两个进程。

## 设计

从四类原测试集按冻结顺序每类取两张映射改变和一张等长对照，共 12 张主样本。其余 6 张映射改变的图仅跑 mapper 四组。这个样本有意放大了 token 长度差异，不能直接估计全量提升。主实验 12×27 加专项 6×4，共 348 次。以历史 T4 每次 11 秒估计，纯编辑约 64 分钟，新增诊断、反演、加载和指标另计。所有方法均重跑以确保逐图配对。固定 SD1.4、30 步、τ=0.4、编辑 CFG 7.5，反演 CFG 除 inverse75 外均为 1。所有方法共享同一样本同一 CFG 的初始 latent。无训练，不将标注掩码用于生成。

| 模块 | 方法及区别 |
|---|---|
| 历史对照 | p2p、soft_fixed、soft_adaptive |
| Token Mapper | p2p_offset、adaptive_offset 从词位置重建变长块并平移后缀，溢出 padding 合并到末列。与原版 p2p 和 soft_adaptive 配对。其他变体均保持原版映射。 |
| 调度 | constant 前 12 步总量匹配 soft_fixed，plateau 前 8 步保持 1、后 8 步余弦衰减，总量匹配 P2P |
| 信号 | text、attention、reverse 分别只用文本、只用 JS、反转 JS 符号。text_matched、attention_matched、reverse_matched 逐图重放，缩放至 soft_adaptive 累计权重，单步上限 1。 |
| 归一化 | p2p_norm、fixed_norm、adaptive_norm 沿 token 维归一化。keep_edit_mass 优先保留编辑词分量，只缩放剩余词，不可行时回退整行归一化。 |
| 自适应验证 | shuffle 重放同类下一张的曲线，category_mean 重放同类均值，属于使用同批样本的诊断性对照。 |
| 空间 | spatial 取 16² 和 32² 源与目标编辑词热图的软并集，经 EMA、扩张和平滑，在第 6–23 步以 0.25 倍背景权重向源 latent 回拉。spatial_norm 同时归一化，global_pull 用当步背景权重均值。 |
| 分层 | resolution 在 8、16、32、64 边长分别用余弦窗、0.85 倍余弦窗、自适应、0.5 倍自适应。low_only 只改 8 和 16，high_only 只改 64。layer_head 逐层逐头跟踪前步 JS 的 EMA。 |
| 反演 | inverse75 用 CFG 7.5 反演，生成沿用 soft_adaptive。 |

## 结果

- plan.json 列出入选 ID，coverage.json 列出生成数、评测数和待完成任务，launch.json 记录启动状态。意外终止时以各 run.json 为准。
- runs/样本ID/方法/ 中有 edit.png、source.png（同 CFG 源分支重建）、run.json（每步权重、JS、行和偏差、分族指标），空间方法有有效热图时另存 mask.png。
- raw_metrics.csv 包含七项原始指标、目标相对源文本的 CLIP 分差变化、重建相关背景 LPIPS。空间组额外记录 IoU 和注意力泄漏率。summary.csv 和 categories.csv 仅汇总 12 张主样本。
- paired.csv 按方法减参照计算逐图差值及 2000 次类别分层 bootstrap 区间，mapper 比较使用所有 14 张异常图，其他使用主样本。norm_interaction 是自适应归一化增益减固定归一化增益。screen.csv 在评测完成后标注 CLIP Edit 上升且背景 LPIPS 相对恶化不超过 5% 的组合。小样本筛选仅用于探索。
- blind 下为原图、A、B 对照及 scores.csv，按目标达成、背景保持、伪影更少分别填 A、B 或平局。blind_key.csv 单独保存对应关系。

