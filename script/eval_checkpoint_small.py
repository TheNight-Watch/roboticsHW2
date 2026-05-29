#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path

import dill
import hydra
import torch
import wandb
from omegaconf import OmegaConf, open_dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def maybe_set(node, key, value):
    if key in node:
        node[key] = value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n_test", type=int, default=1)
    parser.add_argument("--n_train", type=int, default=0)
    parser.add_argument("--n_test_vis", type=int, default=1)
    parser.add_argument("--n_train_vis", type=int, default=0)
    parser.add_argument("--n_envs", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=300)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = torch.load(open(args.checkpoint, "rb"), pickle_module=dill, map_location="cpu", weights_only=False)
    cfg = payload["cfg"]
    with open_dict(cfg):
        cfg.training.device = args.device
        runner = cfg.task.env_runner
        maybe_set(runner, "n_test", args.n_test)
        maybe_set(runner, "n_train", args.n_train)
        maybe_set(runner, "n_test_vis", args.n_test_vis)
        maybe_set(runner, "n_train_vis", args.n_train_vis)
        maybe_set(runner, "n_envs", args.n_envs)
        maybe_set(runner, "max_steps", args.max_steps)
        if "logging" in cfg:
            cfg.logging.mode = "offline"

    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir=str(output_dir))
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    device = torch.device(args.device)
    policy.to(device)
    policy.eval()

    env_runner = hydra.utils.instantiate(cfg.task.env_runner, output_dir=str(output_dir))
    runner_log = env_runner.run(policy)
    json_log = {}
    for key, value in runner_log.items():
        if isinstance(value, wandb.sdk.data_types.video.Video):
            json_log[key] = value._path
        else:
            try:
                json.dumps(value)
                json_log[key] = value
            except TypeError:
                json_log[key] = str(value)
    (output_dir / "eval_log.json").write_text(json.dumps(json_log, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(json_log, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
