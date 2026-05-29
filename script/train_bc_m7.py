#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import zarr
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class BCPolicy(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, state):
        return self.net(state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zarr_path", default="data/roboterax_M7_pickplace_example_initial.zarr")
    parser.add_argument("--output_dir", default="data/outputs/m7_bc")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    root = zarr.open(args.zarr_path, mode="r")
    state = root["data/state"][:].astype(np.float32)
    action = root["data/action"][:].astype(np.float32)
    n = len(state)
    indices = np.arange(n)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(indices)
    n_val = max(1, int(0.1 * n))
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    state_mean = state[train_idx].mean(axis=0, keepdims=True)
    state_std = state[train_idx].std(axis=0, keepdims=True) + 1e-6
    action_mean = action[train_idx].mean(axis=0, keepdims=True)
    action_std = action[train_idx].std(axis=0, keepdims=True) + 1e-6
    state_n = (state - state_mean) / state_std
    action_n = (action - action_mean) / action_std

    train_ds = TensorDataset(torch.from_numpy(state_n[train_idx]), torch.from_numpy(action_n[train_idx]))
    val_ds = TensorDataset(torch.from_numpy(state_n[val_idx]), torch.from_numpy(action_n[val_idx]))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = BCPolicy(state.shape[1], action.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)
    logs = []
    for epoch in range(args.epochs):
        model.train()
        train_losses = []
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            loss = torch.nn.functional.mse_loss(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_losses.append(loss.item())
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                val_losses.append(torch.nn.functional.mse_loss(model(x), y).item())
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": float(np.mean(val_losses)),
        }
        logs.append(row)
        print(json.dumps(row))

    torch.save(
        {
            "model": model.state_dict(),
            "state_mean": state_mean,
            "state_std": state_std,
            "action_mean": action_mean,
            "action_std": action_std,
        },
        out_dir / "bc_policy.pt",
    )
    (out_dir / "logs.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")

    model.eval()
    with torch.no_grad():
        all_state = torch.from_numpy(state_n).to(device)
        pred_n = model(all_state).cpu().numpy()
    pred = pred_n * action_std + action_mean
    raw_action_mse_all = float(np.mean((pred - action) ** 2))
    score = float(1.0 / (1.0 + raw_action_mse_all))
    summary = {
        "epochs": args.epochs,
        "frames": int(n),
        "state_dim": int(state.shape[1]),
        "action_dim": int(action.shape[1]),
        "final_train_loss": float(logs[-1]["train_loss"]),
        "final_val_loss_normalized": float(logs[-1]["val_loss"]),
        "raw_action_mse_all": raw_action_mse_all,
        "score": score,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([x["epoch"] for x in logs], [x["train_loss"] for x in logs], label="train")
    ax.plot([x["epoch"] for x in logs], [x["val_loss"] for x in logs], label="val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("normalized MSE")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "bc_loss_curve.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
