import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.dataset.m7_star1_dataset import M7Star1Dataset
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner


class Star1M7Runner(BaseImageRunner):
    def __init__(
        self,
        output_dir,
        zarr_path,
        horizon=16,
        n_obs_steps=2,
        n_action_steps=8,
        n_eval=8,
        seed=42,
    ):
        super().__init__(output_dir)
        self.zarr_path = zarr_path
        self.horizon = horizon
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.n_eval = n_eval
        self.seed = seed

    def run(self, policy):
        dataset = M7Star1Dataset(
            self.zarr_path,
            horizon=self.horizon,
            pad_before=self.n_obs_steps - 1,
            pad_after=self.n_action_steps - 1,
            seed=self.seed,
            val_ratio=0.1,
        ).get_validation_dataset()
        n = min(self.n_eval, len(dataset))
        if n == 0:
            return {"test_mean_score": 0.0, "test/action_mse": float("nan")}

        device = policy.device
        errors = []
        pred_trajs = []
        gt_trajs = []
        with torch.no_grad():
            for idx in range(n):
                item = dataset[idx]
                obs = {
                    k: v[: self.n_obs_steps].unsqueeze(0).to(device)
                    for k, v in item["obs"].items()
                }
                gt = item["action"][: self.n_action_steps].cpu().numpy()
                result = policy.predict_action(obs)
                pred = result["action"][0].detach().cpu().numpy()[: self.n_action_steps]
                errors.append(float(np.mean((pred - gt) ** 2)))
                pred_trajs.append(pred)
                gt_trajs.append(gt)
                del result
                dict_apply(obs, lambda x: x.cpu())

        out_dir = Path(self.output_dir)
        media_dir = out_dir / "media"
        media_dir.mkdir(parents=True, exist_ok=True)
        pred_arr = np.asarray(pred_trajs)
        gt_arr = np.asarray(gt_trajs)
        np.savez(media_dir / "m7_offline_rollouts.npz", pred=pred_arr, gt=gt_arr)

        dims = min(4, pred_arr.shape[-1])
        fig, axes = plt.subplots(dims, 1, figsize=(8, 2.2 * dims), sharex=True)
        if dims == 1:
            axes = [axes]
        t = np.arange(pred_arr.shape[1])
        for d, ax in enumerate(axes):
            ax.plot(t, gt_arr[0, :, d], label="gt", linewidth=2)
            ax.plot(t, pred_arr[0, :, d], label="pred", linewidth=2)
            ax.set_ylabel(f"a{d}")
            ax.grid(True, alpha=0.3)
        axes[0].legend()
        axes[-1].set_xlabel("action step")
        fig.tight_layout()
        plot_path = media_dir / "m7_action_rollout_comparison.png"
        fig.savefig(plot_path, dpi=160)
        plt.close(fig)

        mse = float(np.mean(errors))
        score = float(1.0 / (1.0 + mse))
        log = {
            "test_mean_score": score,
            "test/action_mse": mse,
            "test/n_eval": n,
            "test/plot": str(plot_path),
        }
        (out_dir / "m7_offline_eval.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
        return log
