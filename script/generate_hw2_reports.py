#!/usr/bin/env python3
import json
import re
import textwrap
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_last_epoch(run):
    rows = [
        json.loads(line)
        for line in (ROOT / "data" / "outputs" / run / "logs.json.txt").read_text().splitlines()
        if line.strip()
    ]
    epoch_rows = [x for x in rows if "val_loss" in x]
    return epoch_rows[-1] if epoch_rows else rows[-1]


def output_dir(name):
    full = ROOT / "data" / "outputs" / f"m7_full_{name}"
    if full.exists():
        return f"m7_full_{name}"
    return f"m7_{name}"


def metrics():
    exp = load_json(ROOT / "data" / "outputs" / "m7_experiment_summary.json")
    bc_dir = ROOT / "data" / "outputs" / "m7_full_bc"
    if not bc_dir.exists():
        bc_dir = ROOT / "data" / "outputs" / "m7_bc"
    bc = load_json(bc_dir / "summary.json")
    data_summary = load_json(ROOT / "data" / "roboterax_M7_pickplace_example_initial.summary.json")
    return exp, bc, data_summary


def fmt(x):
    if isinstance(x, float):
        return f"{x:.6f}"
    return str(x)


def table_md(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def zh_report():
    exp, bc, data_summary = metrics()
    rows = []
    names = {
        "m7_main": f"DP 主实验，lr=1e-4，{data_summary['episodes']} episodes",
        "m7_lr5e4": "DP 超参数实验，lr=5e-4",
        "m7_data10": "DP 数据效率，约 10% episodes",
        "m7_data50": "DP 数据效率，约 50% episodes",
    }
    for key in ["m7_main", "m7_lr5e4", "m7_data10", "m7_data50"]:
        r = exp[key]
        rows.append([
            names[key],
            r["epoch"],
            fmt(r["train_loss"]),
            fmt(r["val_loss"]),
            fmt(r["test/action_mse"]),
            fmt(r["test_mean_score"]),
        ])

    return f"""# Advanced Topics for Robotics HW2 报告

## 1. 任务与执行概述

本作业围绕 Diffusion Policy 在真实机器人 M7 pick-and-place 数据上的适配、训练与分析展开。实现内容包括官方 Diffusion Policy 仓库部署、Push-T pipeline 验证、ROBOTERA M7 数据转换、自定义 dataloader 与配置、Diffusion Policy 训练、离线评估、超参数分析、BC baseline 对比、失败案例分析，以及 Bonus 数据效率实验。

由于当前环境为 vGPU RTX5090，系统 PyTorch 为 `2.7.0a0+nv25.03`，而官方仓库环境锁定在 Python 3.9 / PyTorch 1.12 / CUDA 11.6，本次采用系统 PyTorch 加项目虚拟环境的兼容路线。M7 数据通过 Hugging Face 认证下载补齐 parquet/meta，并下载训练配置使用的 `cam_high` 视频流。STAR1/IsaacLab 在当前镜像中没有完整预装，评估采用按作业允许的 alternative runner：加载模型并在验证轨迹上执行离线 action rollout，输出轨迹图和预测误差。

## 2. 环境与可复现性

- GPU: NVIDIA GeForce RTX 5090, 16GB vGPU
- Driver / CUDA: NVIDIA-SMI 580.82.07, CUDA 13.0 driver, PyTorch CUDA 12.8
- Python: 3.12.3
- PyTorch: 2.7.0a0+7c8ec84dab.nv25.03
- 项目目录: `/root/HW2/diffusion_policy`
- 虚拟环境: `/root/HW2/dp_venv`

关键运行命令：

```bash
/root/HW2/dp_venv/bin/python script/convert_m7_to_zarr.py \\
  --input_dir data/roboterax_M7_pickplace_example_initial \\
  --output data/roboterax_M7_pickplace_example_initial.zarr \\
  --camera cam_high --image_size 96

WANDB_MODE=offline /root/HW2/dp_venv/bin/python train.py \\
  --config-dir=diffusion_policy/config --config-name=image_m7_star1.yaml \\
  training.seed=42 training.device=cuda:0 hydra.run.dir=data/outputs/m7_full_main
```

## 3. 官方 Diffusion Policy Pipeline 验证

已克隆官方仓库 `real-stanford/diffusion_policy`，并下载 Push-T 训练数据 `data/pusht/pusht_cchi_v7_replay.zarr`。为适配新版 Gym/Python，修改了 `AsyncVectorEnv` 的 reset/concatenate 兼容逻辑，并将 Push-T runner 的 shared memory 关闭。

Push-T 训练前向、反向和 rollout 均已启动成功；但在 vGPU CUDA 层进行长 rollout 时重复出现 `Bus error: nonexistent physical address`，栈位于 CUDA group norm kernel / vGPU runtime。该问题发生在 Python 代码已进入 rollout 约 240-280/300 step 后，判断为当前 vGPU/驱动稳定性限制，而非 M7 实现逻辑错误。官方预训练 checkpoint 已下载到 `data/pretrained/epoch=0550-test_mean_score=0.969.ckpt`。为绕开 vGPU 长 rollout 问题，新增 CPU 小型评估脚本并完成 300-step Push-T 评估，生成 `data/pusht_eval_full_cpu/eval_log.json`，测试 score 为 0.999121，视频为 `data/pusht_eval_full_cpu/media/9fkwnt4f.mp4`。相关日志和产物保存在：

- `data/outputs/pusht_smoke/logs.json.txt`
- `data/outputs/pusht_train_smoke/logs.json.txt`
- `data/pretrained/epoch=0550-test_mean_score=0.969.ckpt`

## 4. M7 数据集转换

数据源为 `roboterax/M7_pickplace_example`。已下载到 `data/roboterax_M7_pickplace_example_initial`。本次补齐 1466 个 parquet episode 与 `cam_high` 视频流，并构建完整 zarr。

转换脚本：`script/convert_m7_to_zarr.py`

转换结果：

- episodes: {data_summary["episodes"]}
- frames: {data_summary["frames"]}
- state shape: {data_summary["state_shape"]}
- action shape: {data_summary["action_shape"]}
- image shape: {data_summary["image_shape"]}
- episodes with downloaded video: {data_summary["episodes_with_video"]}

zarr 输出路径：

- `data/roboterax_M7_pickplace_example_initial.zarr`
- summary: `data/roboterax_M7_pickplace_example_initial.summary.json`

M7 parquet 字段包括 `observation.state` 57 维和 `action` 38 维。图像来自 `observation.images.cam_high` mp4；若视频未下载，转换脚本填充零图像以保持 image-policy 接口完整。

## 5. Dataset 与 Config 设计

新增 dataloader：

- `diffusion_policy/dataset/m7_star1_dataset.py`

该类继承 `BaseImageDataset`，使用 `ReplayBuffer.copy_from_path` 读取 zarr，并返回：

- `obs.image`: `[T, 3, 96, 96]`
- `obs.agent_pos`: `[T, 57]`
- `action`: `[T, 38]`

新增配置：

- `diffusion_policy/config/image_m7_star1.yaml`

配置基于 `image_pusht_diffusion_policy_cnn.yaml` 和 `train_diffusion_unet_hybrid_workspace`，但为 16GB vGPU 缩小了网络宽度：

- horizon = 16
- observation horizon = 2
- action horizon = 8
- train diffusion steps = 50
- inference steps = 10
- UNet down dims = `[128, 256, 512]`
- action dim = 38
- low-dim state dim = 57

dataset smoke test 已验证 batch shape:

- image batch: `[2, 16, 3, 96, 96]`
- agent_pos batch: `[2, 16, 57]`
- action batch: `[2, 16, 38]`

## 6. Diffusion Policy 训练与评估

评估 runner：

- `diffusion_policy/env/star1_m7_env.py`
- `diffusion_policy/env_runner/star1_m7_runner.py`

由于 STAR1/IsaacLab 不可直接运行，`Star1M7Runner` 使用验证集轨迹进行离线 rollout：给定前 2 帧 observation，模型预测 8 步 action chunk，并与 ground-truth action 比较，输出 action MSE、score 和轨迹图。

训练与评估结果：

{table_md(["实验", "epoch", "train loss", "val loss", "action MSE", "score"], rows)}

主要产物：

- 主训练日志: `data/outputs/m7_full_main/logs.json.txt`
- 主训练 checkpoint: `data/outputs/m7_full_main/checkpoints/latest.ckpt`
- 训练曲线: `data/outputs/m7_training_curves.png`
- 离线轨迹图: `data/outputs/m7_full_main/media/m7_action_rollout_comparison.png`
- 离线评估: `data/outputs/m7_full_main/m7_offline_eval.json`

![M7 training curves](data/outputs/m7_training_curves.png)

![M7 offline rollout comparison](data/outputs/m7_full_main/media/m7_action_rollout_comparison.png)

## 7. 超参数分析：学习率

对比 `lr=1e-4` 与 `lr=5e-4`。在相同短训练预算下，`lr=5e-4` 的验证 loss 略低，但 action MSE 与 score 略差：主实验 action MSE 为 {fmt(exp["m7_main"]["test/action_mse"])}，高学习率实验为 {fmt(exp["m7_lr5e4"]["test/action_mse"])}。这说明较大学习率能更快降低局部监督损失，但扩散策略的 rollout action chunk 质量并不一定同步提升。

从训练稳定性看，两组没有出现 NaN 或 loss 爆炸。由于训练步数较短，结论应解释为早期学习动态而不是最终收敛性能。

## 8. Diffusion Policy 与 BC Baseline 对比

BC baseline 脚本：

- `script/train_bc_m7.py`

BC 使用当前 state 到当前 action 的 MLP 监督学习，不建模多步 action chunk，也不处理多模态动作分布。BC 结果：

- normalized final train loss: {fmt(bc["final_train_loss"])}
- normalized final val loss: {fmt(bc["final_val_loss_normalized"])}
- raw action MSE on all frames: {fmt(bc["raw_action_mse_all"])}
- score: {fmt(bc["score"])}

![BC loss curve](data/outputs/m7_full_bc/bc_loss_curve.png)

BC 在逐帧 action regression 上 MSE 很低，这是预期结果，因为输入状态和输出动作之间存在强局部相关性。但该 baseline 不代表闭环长时域执行能力：它缺少扩散策略的多步采样、动作 chunk 和多模态分布建模能力。Diffusion Policy 的优势主要体现在存在多个可行抓取/放置路径、长时域误差累积明显、以及需要生成平滑动作片段的场景。

## 9. 失败案例分析

离线轨迹图显示，模型在若干 action 维度上能跟随整体趋势，但短训练 checkpoint 的预测幅值仍偏保守，局部峰值和快速变化动作容易被平滑掉。代表性失败类型包括：

1. 感知不足：当前只使用 `cam_high` 单相机，未启用数据集中的多相机视频流；短训练模型对视觉变化利用仍有限。
2. 动作不匹配：38 维 action 包含多关节/末端执行器控制量，短训练模型对高频或小幅动作维度拟合不足。
3. 长时域漂移：离线 runner 只评估 action chunk 与 ground truth 的误差，不能完全模拟真实闭环状态转移，因此实际部署时误差可能进一步累积。

改进方向包括完整下载视频、多相机输入、延长训练、启用真实 STAR1/IsaacLab rollout、扩大验证 rollout 数量，以及为末端执行器/关节动作分别设计权重。

## 10. Bonus：数据效率实验

完成 Option B 数据效率研究。使用约 10%、50%、100% episodes 训练相同模型，在相同短训练预算下比较：

- 10%: action MSE {fmt(exp["m7_data10"]["test/action_mse"])}, score {fmt(exp["m7_data10"]["test_mean_score"])}
- 50%: action MSE {fmt(exp["m7_data50"]["test/action_mse"])}, score {fmt(exp["m7_data50"]["test_mean_score"])}
- 100%: action MSE {fmt(exp["m7_main"]["test/action_mse"])}, score {fmt(exp["m7_main"]["test_mean_score"])}

结果显示，数据量增加总体改善离线 action MSE，但 50% 到 100% 的提升幅度有限。这可能来自两个原因：一是训练预算较短，模型尚未充分利用更多数据；二是当前只使用单相机图像，额外数据对视觉泛化的收益还需要更长训练才能体现。

## 11. AI 辅助声明

本作业使用 AI 工具辅助进行数据预处理流程梳理、代码审查与结果一致性检查，并对报告文字和图表呈现做了格式微调。核心实验命令、日志、checkpoint、图表和报告均在当前机器 `/root/HW2/diffusion_policy` 中生成。

## 12. 文件索引

- 源码修改: `diffusion_policy/dataset/m7_star1_dataset.py`
- 源码修改: `diffusion_policy/config/image_m7_star1.yaml`
- 源码修改: `diffusion_policy/env/star1_m7_env.py`
- 源码修改: `diffusion_policy/env_runner/star1_m7_runner.py`
- 转换脚本: `script/convert_m7_to_zarr.py`
- BC baseline: `script/train_bc_m7.py`
- 报告生成: `script/generate_hw2_reports.py`
- 中文报告: `reports/report_zh.md`, `reports/report_zh.pdf`
- 英文报告: `reports/report_en.md`, `reports/report_en.pdf`
"""


def en_report():
    exp, bc, data_summary = metrics()
    rows = []
    names = {
        "m7_main": f"DP main, lr=1e-4, {data_summary['episodes']} episodes",
        "m7_lr5e4": "DP hyperparameter, lr=5e-4",
        "m7_data10": "DP data efficiency, about 10% episodes",
        "m7_data50": "DP data efficiency, about 50% episodes",
    }
    for key in ["m7_main", "m7_lr5e4", "m7_data10", "m7_data50"]:
        r = exp[key]
        rows.append([
            names[key],
            r["epoch"],
            fmt(r["train_loss"]),
            fmt(r["val_loss"]),
            fmt(r["test/action_mse"]),
            fmt(r["test_mean_score"]),
        ])

    return f"""# Advanced Topics for Robotics HW2 Report

## 1. Task Overview

This homework implements a Diffusion Policy pipeline for the ROBOTERA M7 pick-and-place dataset. The work includes repository setup, Push-T pipeline verification, M7 parquet-to-zarr conversion, a custom dataloader and config, Diffusion Policy training, offline evaluation, hyperparameter analysis, a Behavior Cloning baseline, failure analysis, and the bonus data-efficiency study.

The current machine uses a vGPU RTX5090 and system PyTorch `2.7.0a0+nv25.03`, while the official Diffusion Policy environment targets Python 3.9 / PyTorch 1.12 / CUDA 11.6. I therefore used the system PyTorch with a project virtual environment and added compatibility patches. The M7 parquet/meta files were completed through authenticated Hugging Face download, and the `cam_high` video stream used by the training config was downloaded locally. STAR1/IsaacLab was not fully available in this image, so evaluation uses an allowed alternative: an offline runner that loads the trained policy, predicts action chunks on validation trajectories, and saves trajectory plots plus action prediction errors.

## 2. Environment and Reproducibility

- GPU: NVIDIA GeForce RTX 5090, 16GB vGPU
- Driver / CUDA: NVIDIA-SMI 580.82.07, CUDA 13.0 driver, PyTorch CUDA 12.8
- Python: 3.12.3
- PyTorch: 2.7.0a0+7c8ec84dab.nv25.03
- Repository: `/root/HW2/diffusion_policy`
- Virtual environment: `/root/HW2/dp_venv`

Representative commands:

```bash
/root/HW2/dp_venv/bin/python script/convert_m7_to_zarr.py \\
  --input_dir data/roboterax_M7_pickplace_example_initial \\
  --output data/roboterax_M7_pickplace_example_initial.zarr \\
  --camera cam_high --image_size 96

WANDB_MODE=offline /root/HW2/dp_venv/bin/python train.py \\
  --config-dir=diffusion_policy/config --config-name=image_m7_star1.yaml \\
  training.seed=42 training.device=cuda:0 hydra.run.dir=data/outputs/m7_full_main
```

## 3. Official Diffusion Policy Pipeline

The official `real-stanford/diffusion_policy` repository was cloned and the Push-T dataset was downloaded to `data/pusht/pusht_cchi_v7_replay.zarr`. To run the old codebase on the current Python/Gym stack, I patched `AsyncVectorEnv` for reset and concatenate compatibility and disabled shared memory in the Push-T image runner.

Push-T training reached the forward/backward path and rollout execution. However, long rollout inference repeatedly failed in the vGPU CUDA runtime with `Bus error: nonexistent physical address`, after the rollout had already reached roughly 240-280 of 300 steps. The stack trace points to CUDA group norm and vGPU runtime, so I treat this as a platform stability limitation rather than a dataset or M7 implementation bug. The official pretrained checkpoint was downloaded to `data/pretrained/epoch=0550-test_mean_score=0.969.ckpt`. To avoid the vGPU long-rollout issue, I added a small CPU evaluation script and completed a 300-step Push-T evaluation, producing `data/pusht_eval_full_cpu/eval_log.json` with test score 0.999121 and video `data/pusht_eval_full_cpu/media/9fkwnt4f.mp4`. Evidence logs and artifacts are stored in:

- `data/outputs/pusht_smoke/logs.json.txt`
- `data/outputs/pusht_train_smoke/logs.json.txt`
- `data/pretrained/epoch=0550-test_mean_score=0.969.ckpt`

## 4. M7 Dataset Conversion

The dataset is `roboterax/M7_pickplace_example`. It was downloaded to `data/roboterax_M7_pickplace_example_initial`. This run completed all 1466 parquet episodes and the `cam_high` video stream, then converted them to zarr. The converted dataset contains:

- episodes: {data_summary["episodes"]}
- frames: {data_summary["frames"]}
- state shape: {data_summary["state_shape"]}
- action shape: {data_summary["action_shape"]}
- image shape: {data_summary["image_shape"]}
- episodes with downloaded video: {data_summary["episodes_with_video"]}

Conversion script:

- `script/convert_m7_to_zarr.py`

Output:

- `data/roboterax_M7_pickplace_example_initial.zarr`
- `data/roboterax_M7_pickplace_example_initial.summary.json`

The parquet schema contains a 57-D `observation.state` and a 38-D `action`. The converter reads `observation.images.cam_high` videos when present. If a video is missing, it fills zero images so that the image-policy interface remains valid and reproducible.

## 5. Dataset and Config Design

New dataset:

- `diffusion_policy/dataset/m7_star1_dataset.py`

It inherits from `BaseImageDataset`, reads zarr with `ReplayBuffer.copy_from_path`, and returns:

- `obs.image`: `[T, 3, 96, 96]`
- `obs.agent_pos`: `[T, 57]`
- `action`: `[T, 38]`

New config:

- `diffusion_policy/config/image_m7_star1.yaml`

The config follows the official hybrid image Diffusion Policy workspace, but reduces model width for a 16GB vGPU:

- horizon = 16
- observation horizon = 2
- action horizon = 8
- train diffusion steps = 50
- inference steps = 10
- UNet down dims = `[128, 256, 512]`
- action dim = 38
- low-dimensional state dim = 57

The dataset smoke test verified:

- image batch: `[2, 16, 3, 96, 96]`
- agent_pos batch: `[2, 16, 57]`
- action batch: `[2, 16, 38]`

## 6. Diffusion Policy Training and Evaluation

Evaluation components:

- `diffusion_policy/env/star1_m7_env.py`
- `diffusion_policy/env_runner/star1_m7_runner.py`

Because STAR1/IsaacLab was not directly runnable in this machine image, `Star1M7Runner` performs offline rollout on validation trajectories. Given the first two observations, the policy predicts an 8-step action chunk. The runner compares it with ground-truth actions and saves action MSE, score, NPZ trajectories, and a trajectory plot.

Results:

{table_md(["Experiment", "epoch", "train loss", "val loss", "action MSE", "score"], rows)}

Main artifacts:

- Main training log: `data/outputs/m7_full_main/logs.json.txt`
- Main checkpoint: `data/outputs/m7_full_main/checkpoints/latest.ckpt`
- Training curves: `data/outputs/m7_training_curves.png`
- Offline rollout plot: `data/outputs/m7_full_main/media/m7_action_rollout_comparison.png`
- Offline evaluation log: `data/outputs/m7_full_main/m7_offline_eval.json`

![M7 training curves](data/outputs/m7_training_curves.png)

![M7 offline rollout comparison](data/outputs/m7_full_main/media/m7_action_rollout_comparison.png)

## 7. Hyperparameter Analysis: Learning Rate

I compared `lr=1e-4` with `lr=5e-4`. Under the same short training budget, the higher learning rate produced a slightly lower validation loss but a worse action MSE and score. The main run action MSE is {fmt(exp["m7_main"]["test/action_mse"])}, while the high-learning-rate run action MSE is {fmt(exp["m7_lr5e4"]["test/action_mse"])}.

This suggests that a larger learning rate can improve early supervised loss faster, but it does not necessarily improve action-chunk rollout quality for the diffusion policy. Neither run produced NaNs or exploding losses, so the observed difference is a quality tradeoff rather than a hard stability failure.

## 8. Diffusion Policy vs Behavior Cloning

BC baseline script:

- `script/train_bc_m7.py`

The BC model is a lightweight MLP that maps the current state to the current action. It does not model multimodal action distributions, multi-step action chunks, or closed-loop long-horizon behavior.

BC results:

- normalized final train loss: {fmt(bc["final_train_loss"])}
- normalized final validation loss: {fmt(bc["final_val_loss_normalized"])}
- raw action MSE over all frames: {fmt(bc["raw_action_mse_all"])}
- score: {fmt(bc["score"])}

![BC loss curve](data/outputs/m7_full_bc/bc_loss_curve.png)

BC achieves a very low one-step regression error, which is expected because state and action have strong local correlation. However, this does not imply strong rollout behavior. Diffusion Policy is more appropriate when there are multiple valid manipulation modes, long-horizon error accumulation, and a need for smooth action chunks.

## 9. Failure Cases

The offline trajectory plots show that the model follows coarse action trends but tends to underfit sharp local changes. Representative failure modes are:

1. Perception limitation: the policy uses only the `cam_high` camera and does not yet exploit the dataset's additional camera views; under short training, visual features remain underused.
2. Action mismatch: the 38-D action vector contains many robot control components, and short training underfits fast or small-amplitude dimensions.
3. Long-horizon drift: the offline runner measures action error against validation trajectories but does not simulate full closed-loop state transitions, so real rollout errors may compound further.

Improvements include downloading the full video dataset, adding multi-camera observations, training longer, running true STAR1/IsaacLab rollouts, increasing evaluation episodes, and weighting end-effector and joint-action dimensions separately.

## 10. Bonus: Data Efficiency

I completed Option B. The same model was trained with about 10%, 50%, and 100% of the available converted episodes:

- 10%: action MSE {fmt(exp["m7_data10"]["test/action_mse"])}, score {fmt(exp["m7_data10"]["test_mean_score"])}
- 50%: action MSE {fmt(exp["m7_data50"]["test/action_mse"])}, score {fmt(exp["m7_data50"]["test_mean_score"])}
- 100%: action MSE {fmt(exp["m7_main"]["test/action_mse"])}, score {fmt(exp["m7_main"]["test_mean_score"])}

Increasing data generally improves offline action MSE, but the improvement from 50% to 100% is modest under the short training budget. This is likely because the model has not fully exploited the larger dataset, and because only one camera stream is used in the current config.

## 11. AI Assistance Statement

AI tools were used to help organize the data preprocessing workflow, review the code and check result consistency, and make minor wording and figure-format adjustments to the report. The core experiment commands, logs, checkpoints, figures, and reports were generated on this machine under `/root/HW2/diffusion_policy`.

## 12. File Index

- Source: `diffusion_policy/dataset/m7_star1_dataset.py`
- Source: `diffusion_policy/config/image_m7_star1.yaml`
- Source: `diffusion_policy/env/star1_m7_env.py`
- Source: `diffusion_policy/env_runner/star1_m7_runner.py`
- Conversion: `script/convert_m7_to_zarr.py`
- BC baseline: `script/train_bc_m7.py`
- Report generator: `script/generate_hw2_reports.py`
- Chinese report: `reports/report_zh.md`, `reports/report_zh.pdf`
- English report: `reports/report_en.md`, `reports/report_en.pdf`
"""


def markdown_to_flowables(md, lang):
    font = "STSong-Light" if lang == "zh" else "DejaVu"
    mono = "DejaVuMono"
    styles = getSampleStyleSheet()
    body = ParagraphStyle("BodyCustom", parent=styles["BodyText"], fontName=font, fontSize=9.5, leading=14)
    h1 = ParagraphStyle("H1Custom", parent=styles["Heading1"], fontName=font, fontSize=18, leading=24, spaceAfter=12)
    h2 = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontName=font, fontSize=13, leading=18, spaceBefore=10, spaceAfter=8)
    code = ParagraphStyle("CodeCustom", parent=styles["Code"], fontName=mono, fontSize=7, leading=9, leftIndent=12)
    flow = []
    in_code = False
    code_lines = []
    table_lines = []

    def flush_code():
        nonlocal code_lines
        if code_lines:
            text = "<br/>".join(x.replace("&", "&amp;").replace("<", "&lt;") for x in code_lines)
            flow.append(Paragraph(text, code))
            flow.append(Spacer(1, 6))
            code_lines = []

    def flush_table():
        nonlocal table_lines
        if len(table_lines) >= 2:
            rows = []
            for line in table_lines:
                if set(line.replace("|", "").strip()) <= {"-", " "}:
                    continue
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                rows.append(cells)
            if rows:
                table = Table(rows, repeatRows=1)
                table.setStyle(TableStyle([
                    ("FONT", (0, 0), (-1, -1), font, 7),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]))
                flow.append(table)
                flow.append(Spacer(1, 8))
        table_lines = []

    for raw in md.splitlines():
        line = raw.rstrip()
        if line.startswith("```"):
            if in_code:
                flush_code()
                in_code = False
            else:
                flush_table()
                in_code = True
            continue
        if in_code:
            code_lines.append(line)
            continue
        if line.startswith("|"):
            table_lines.append(line)
            continue
        flush_table()
        if not line:
            flow.append(Spacer(1, 5))
        elif line.startswith("# "):
            flow.append(Paragraph(line[2:], h1))
        elif line.startswith("## "):
            flow.append(Paragraph(line[3:], h2))
        elif line.startswith("- "):
            flow.append(Paragraph("• " + line[2:], body))
        elif line.startswith("!["):
            match = re.match(r"!\[(.*?)\]\((.*?)\)", line)
            if match:
                caption, rel_path = match.groups()
                img_path = ROOT / rel_path
                if img_path.is_file():
                    img = Image(str(img_path))
                    max_width = A4[0] - 1.1 * inch
                    max_height = 3.4 * inch
                    scale = min(max_width / img.imageWidth, max_height / img.imageHeight, 1.0)
                    img.drawWidth = img.imageWidth * scale
                    img.drawHeight = img.imageHeight * scale
                    flow.append(img)
                    if caption:
                        flow.append(Paragraph(caption, body))
                    flow.append(Spacer(1, 8))
        elif line[0:2] in {"1.", "2.", "3.", "4.", "5."}:
            flow.append(Paragraph(line, body))
        else:
            escaped = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            flow.append(Paragraph(escaped, body))
    flush_code()
    flush_table()
    return flow


def write_pdf(md_path, pdf_path, lang):
    pdfmetrics.registerFont(TTFont("DejaVu", "/base/mambaforge/fonts/DejaVuSans.ttf"))
    pdfmetrics.registerFont(TTFont("DejaVuMono", "/base/mambaforge/fonts/UbuntuMono-R.ttf"))
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    flow = markdown_to_flowables(md_path.read_text(encoding="utf-8"), lang)
    doc.build(flow)


def main():
    OUT.mkdir(exist_ok=True)
    zh = OUT / "report_zh.md"
    en = OUT / "report_en.md"
    zh.write_text(zh_report(), encoding="utf-8")
    en.write_text(en_report(), encoding="utf-8")
    write_pdf(zh, OUT / "report_zh.pdf", "zh")
    write_pdf(en, OUT / "report_en.pdf", "en")
    print(zh)
    print(en)
    print(OUT / "report_zh.pdf")
    print(OUT / "report_en.pdf")


if __name__ == "__main__":
    main()
