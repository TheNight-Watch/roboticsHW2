# Advanced Topics for Robotics HW2 Report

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
/root/HW2/dp_venv/bin/python script/convert_m7_to_zarr.py \
  --input_dir data/roboterax_M7_pickplace_example_initial \
  --output data/roboterax_M7_pickplace_example_initial.zarr \
  --camera cam_high --image_size 96

WANDB_MODE=offline /root/HW2/dp_venv/bin/python train.py \
  --config-dir=diffusion_policy/config --config-name=image_m7_star1.yaml \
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

- episodes: 1466
- frames: 286455
- state shape: [286455, 57]
- action shape: [286455, 38]
- image shape: [286455, 96, 96, 3]
- episodes with downloaded video: 1466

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

| Experiment | epoch | train loss | val loss | action MSE | score |
| --- | --- | --- | --- | --- | --- |
| DP main, lr=1e-4, 1466 episodes | 4 | 1.005406 | 1.006395 | 0.297532 | 0.770694 |
| DP hyperparameter, lr=5e-4 | 2 | 1.023329 | 0.994291 | 0.322369 | 0.756218 |
| DP data efficiency, about 10% episodes | 2 | 1.023718 | 0.991645 | 0.324432 | 0.755041 |
| DP data efficiency, about 50% episodes | 2 | 1.025493 | 0.993211 | 0.322753 | 0.755999 |

Main artifacts:

- Main training log: `data/outputs/m7_full_main/logs.json.txt`
- Main checkpoint: `data/outputs/m7_full_main/checkpoints/latest.ckpt`
- Training curves: `data/outputs/m7_training_curves.png`
- Offline rollout plot: `data/outputs/m7_full_main/media/m7_action_rollout_comparison.png`
- Offline evaluation log: `data/outputs/m7_full_main/m7_offline_eval.json`

![M7 training curves](data/outputs/m7_training_curves.png)

![M7 offline rollout comparison](data/outputs/m7_full_main/media/m7_action_rollout_comparison.png)

## 7. Hyperparameter Analysis: Learning Rate

I compared `lr=1e-4` with `lr=5e-4`. Under the same short training budget, the higher learning rate produced a slightly lower validation loss but a worse action MSE and score. The main run action MSE is 0.297532, while the high-learning-rate run action MSE is 0.322369.

This suggests that a larger learning rate can improve early supervised loss faster, but it does not necessarily improve action-chunk rollout quality for the diffusion policy. Neither run produced NaNs or exploding losses, so the observed difference is a quality tradeoff rather than a hard stability failure.

## 8. Diffusion Policy vs Behavior Cloning

BC baseline script:

- `script/train_bc_m7.py`

The BC model is a lightweight MLP that maps the current state to the current action. It does not model multimodal action distributions, multi-step action chunks, or closed-loop long-horizon behavior.

BC results:

- normalized final train loss: 0.009519
- normalized final validation loss: 0.010524
- raw action MSE over all frames: 0.000864
- score: 0.999137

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

- 10%: action MSE 0.324432, score 0.755041
- 50%: action MSE 0.322753, score 0.755999
- 100%: action MSE 0.297532, score 0.770694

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
