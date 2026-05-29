#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import zarr
from numcodecs import Blosc


def read_video_frames(path, expected_len, image_size):
    if path is None or not path.is_file():
        return np.zeros((expected_len, image_size, image_size, 3), dtype=np.uint8)

    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < expected_len:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
        frames.append(frame)
    cap.release()

    if len(frames) == 0:
        return np.zeros((expected_len, image_size, image_size, 3), dtype=np.uint8)
    while len(frames) < expected_len:
        frames.append(frames[-1].copy())
    return np.asarray(frames[:expected_len], dtype=np.uint8)


def find_video(parquet_path, camera):
    parts = list(parquet_path.parts)
    try:
        data_idx = len(parts) - 1 - parts[::-1].index("data")
    except ValueError:
        return None
    root = Path(*parts[:data_idx])
    rel = Path(*parts[data_idx + 1 :])
    episode = rel.name.replace(".parquet", ".mp4")
    chunk = rel.parent.name
    return root / "videos" / chunk / f"observation.images.{camera}" / episode


def convert(input_dir, output_path, camera, image_size, max_episodes=None):
    input_dir = Path(input_dir)
    parquet_files = sorted(input_dir.glob("**/episode_*.parquet"))
    if max_episodes is not None:
        parquet_files = parquet_files[:max_episodes]
    if not parquet_files:
        raise FileNotFoundError(f"No episode_*.parquet files found under {input_dir}")

    states, actions, images, episode_ends = [], [], [], []
    episode_summaries = []
    total = 0
    for episode_idx, parquet_path in enumerate(parquet_files):
        df = pd.read_parquet(parquet_path)
        state = np.stack(df["observation.state"].to_numpy()).astype(np.float32)
        action = np.stack(df["action"].to_numpy()).astype(np.float32)
        video_path = find_video(parquet_path, camera)
        img = read_video_frames(video_path, len(df), image_size)

        states.append(state)
        actions.append(action)
        images.append(img)
        total += len(df)
        episode_ends.append(total)
        episode_summaries.append({
            "episode": episode_idx,
            "parquet": str(parquet_path),
            "video": str(video_path) if video_path is not None and video_path.is_file() else None,
            "frames": int(len(df)),
        })

    state_arr = np.concatenate(states, axis=0)
    action_arr = np.concatenate(actions, axis=0)
    image_arr = np.concatenate(images, axis=0)
    episode_ends_arr = np.asarray(episode_ends, dtype=np.int64)

    output_path = Path(output_path)
    if output_path.exists():
        import shutil
        shutil.rmtree(output_path)
    root = zarr.open(str(output_path), mode="w")
    data = root.create_group("data")
    meta = root.create_group("meta")
    compressor = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    data.array("state", state_arr, chunks=(min(1024, len(state_arr)), state_arr.shape[1]), compressor=compressor)
    data.array("action", action_arr, chunks=(min(1024, len(action_arr)), action_arr.shape[1]), compressor=compressor)
    data.array("img", image_arr, chunks=(min(128, len(image_arr)), image_size, image_size, 3), compressor=compressor)
    meta.array("episode_ends", episode_ends_arr, chunks=episode_ends_arr.shape, compressor=None)
    root.attrs["source"] = str(input_dir)
    root.attrs["camera"] = camera
    root.attrs["image_size"] = image_size
    root.attrs["state_dim"] = int(state_arr.shape[1])
    root.attrs["action_dim"] = int(action_arr.shape[1])

    summary = {
        "episodes": len(parquet_files),
        "frames": int(total),
        "state_shape": list(state_arr.shape),
        "action_shape": list(action_arr.shape),
        "image_shape": list(image_arr.shape),
        "episodes_with_video": sum(x["video"] is not None for x in episode_summaries),
        "items": episode_summaries,
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--camera", default="cam_high")
    parser.add_argument("--image_size", type=int, default=96)
    parser.add_argument("--max_episodes", type=int, default=None)
    args = parser.parse_args()
    convert(args.input_dir, args.output, args.camera, args.image_size, args.max_episodes)


if __name__ == "__main__":
    main()
