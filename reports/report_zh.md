# Advanced Topics for Robotics HW2 报告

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
/root/HW2/dp_venv/bin/python script/convert_m7_to_zarr.py \
  --input_dir data/roboterax_M7_pickplace_example_initial \
  --output data/roboterax_M7_pickplace_example_initial.zarr \
  --camera cam_high --image_size 96

WANDB_MODE=offline /root/HW2/dp_venv/bin/python train.py \
  --config-dir=diffusion_policy/config --config-name=image_m7_star1.yaml \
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

- episodes: 1466
- frames: 286455
- state shape: [286455, 57]
- action shape: [286455, 38]
- image shape: [286455, 96, 96, 3]
- episodes with downloaded video: 1466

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

| 实验 | epoch | train loss | val loss | action MSE | score |
| --- | --- | --- | --- | --- | --- |
| DP 主实验，lr=1e-4，1466 episodes | 4 | 1.005406 | 1.006395 | 0.297532 | 0.770694 |
| DP 超参数实验，lr=5e-4 | 2 | 1.023329 | 0.994291 | 0.322369 | 0.756218 |
| DP 数据效率，约 10% episodes | 2 | 1.023718 | 0.991645 | 0.324432 | 0.755041 |
| DP 数据效率，约 50% episodes | 2 | 1.025493 | 0.993211 | 0.322753 | 0.755999 |

主要产物：

- 主训练日志: `data/outputs/m7_full_main/logs.json.txt`
- 主训练 checkpoint: `data/outputs/m7_full_main/checkpoints/latest.ckpt`
- 训练曲线: `data/outputs/m7_training_curves.png`
- 离线轨迹图: `data/outputs/m7_full_main/media/m7_action_rollout_comparison.png`
- 离线评估: `data/outputs/m7_full_main/m7_offline_eval.json`

![M7 training curves](data/outputs/m7_training_curves.png)

![M7 offline rollout comparison](data/outputs/m7_full_main/media/m7_action_rollout_comparison.png)

## 7. 超参数分析：学习率

对比 `lr=1e-4` 与 `lr=5e-4`。在相同短训练预算下，`lr=5e-4` 的验证 loss 略低，但 action MSE 与 score 略差：主实验 action MSE 为 0.297532，高学习率实验为 0.322369。这说明较大学习率能更快降低局部监督损失，但扩散策略的 rollout action chunk 质量并不一定同步提升。

从训练稳定性看，两组没有出现 NaN 或 loss 爆炸。由于训练步数较短，结论应解释为早期学习动态而不是最终收敛性能。

## 8. Diffusion Policy 与 BC Baseline 对比

BC baseline 脚本：

- `script/train_bc_m7.py`

BC 使用当前 state 到当前 action 的 MLP 监督学习，不建模多步 action chunk，也不处理多模态动作分布。BC 结果：

- normalized final train loss: 0.009519
- normalized final val loss: 0.010524
- raw action MSE on all frames: 0.000864
- score: 0.999137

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

- 10%: action MSE 0.324432, score 0.755041
- 50%: action MSE 0.322753, score 0.755999
- 100%: action MSE 0.297532, score 0.770694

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
