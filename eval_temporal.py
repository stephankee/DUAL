"""Temporal test that reproduces the ColoRadar DUAL result.

6360 scored frames:

    cd 0.3903  hd 3.5309  cd_2d 0.1648  hd_2d 3.2291  ucd 0.0965  uhd 2.4154
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from dual.network import OUT_CLASSES, NeuralNetworkRadarDetectorDANN
from metrics import calculate_all_metrics_gpu


ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights" / "checkpoint.pth"
SIX = ("cd", "hd", "cd_2d", "hd_2d", "ucd", "uhd")
WINDOW = 3
EXPECTED = {
    "n_valid": 6360,
    "cd": 0.3902577977158926,
    "hd": 3.5308967114900645,
    "cd_2d": 0.16480537887088625,
    "hd_2d": 3.229142267538129,
    "ucd": 0.09651429522138252,
    "uhd": 2.4154404363940536,
}


def log(text):
    print(text, flush=True)


def load_axes(dataset):
    axes = np.load(dataset / "axes.npz", allow_pickle=False)
    return {
        "range_axis": axes["range_bins"].astype(np.float32),
        "azimuth_axis": axes["azimuth_bins"].astype(np.float32),
        "elevation_axis": axes["elevation_bins"].astype(np.float32),
    }


def pair_frames(radar_dir, lidar_dir):
    radar_files = sorted(path for path in radar_dir.glob("*.npy") if path.is_file())
    lidar_files = sorted(path for path in lidar_dir.glob("*.npy") if path.is_file())
    if not radar_files or len(radar_files) != len(lidar_files):
        raise RuntimeError(f"Radar and lidar frame counts differ for {radar_dir.name}")
    return list(zip(radar_files, lidar_files))


def list_sequences(dataset):
    radar_root = dataset / "RadarData"
    lidar_root = dataset / "LidarRawData"
    if not radar_root.is_dir():
        raise FileNotFoundError(radar_root)
    if not lidar_root.is_dir():
        raise FileNotFoundError(lidar_root)
    folders = sorted(path for path in radar_root.iterdir() if path.is_dir())
    if not folders:
        return [("data", pair_frames(radar_root, lidar_root))]
    sequences = []
    for radar_dir in folders:
        lidar_dir = lidar_root / radar_dir.name
        if not lidar_dir.is_dir():
            raise FileNotFoundError(lidar_dir)
        sequences.append((radar_dir.name, pair_frames(radar_dir, lidar_dir)))
    return sequences


def load_model(params, device):
    model = NeuralNetworkRadarDetectorDANN(
        params=params,
        out_classes=OUT_CLASSES,
        encoder_depth=4,
        decoder_channels=(128, 96, 64, 32),
        drop_path_rate=0.1,
        use_neighbour_attn=True,
        use_grid_attn=True,
        seg_lr=2e-3,
        adaptive_sampler_dx_max=5.0,
        adaptive_sampler_dy_max=5.0,
        adaptive_sampler_dyaw_max_deg=50.0,
    )
    state_dict = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    del state_dict
    model.to(device)
    model.eval()
    ckpt_range = model.temporal_smoothing.range_axis.detach().float().cpu().numpy()
    ckpt_azimuth = model.temporal_smoothing.azimuth_axis.detach().float().cpu().numpy()
    if not np.allclose(ckpt_range, params["range_axis"], rtol=0.0, atol=1e-5):
        raise RuntimeError("Checkpoint range axis does not match the dataset axes")
    if not np.allclose(ckpt_azimuth, params["azimuth_axis"], rtol=0.0, atol=1e-5):
        raise RuntimeError("Checkpoint azimuth axis does not match the dataset axes")
    return model


def encode_frames(model, dense_paths, device):
    cubes = [np.load(path, allow_pickle=False).astype(np.float32, copy=False) for path in dense_paths]
    dense = torch.from_numpy(np.stack(cubes, axis=0)).to(device, non_blocking=True)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model.segmodel(model.DopplerReducer(dense))
    if tuple(logits.shape[1:]) != (32, 128, 128):
        raise RuntimeError(f"Unexpected logits shape {tuple(logits.shape)}")
    return logits.detach().to(dtype=torch.bfloat16, device="cpu")


def six_metrics(gt, pred, params):
    if int(gt.sum().item()) == 0 or int(pred.sum().item()) == 0:
        return None
    values = calculate_all_metrics_gpu(
        gt.unsqueeze(0).unsqueeze(0),
        pred.unsqueeze(0).unsqueeze(0),
        params,
        chunk_size=4096,
    )
    return {key: float(values[key]) for key in SIX}


def check_split_forward(model, dense_path, device):
    cubes = [np.load(dense_path[index], allow_pickle=False).astype(np.float32, copy=False) for index in range(WINDOW)]
    dense = torch.from_numpy(np.stack(cubes, axis=0)).unsqueeze(0).to(device)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        full, _poses = model(dense.clone())
        logits = model.segmodel(model.DopplerReducer(dense[0]))
        fused, _pose = model.temporal_smoothing(logits.unsqueeze(0))
    error = float((full.float() - fused.float()).abs().max().item())
    log(f"  split-forward check  max|logit|={error:.3e}")
    if error > 1e-2:
        raise RuntimeError(f"Split forward disagrees with the full network ({error:.3e})")


def eval_scene(model, params, device, name, frames, encode_batch, fusion_batch):
    cache = torch.empty((len(frames), 32, 128, 128), dtype=torch.bfloat16)
    gt_cache = np.empty((len(frames), 32, 128, 128), dtype=np.uint8)
    cursor = 0
    while cursor < len(frames):
        count = min(encode_batch, len(frames) - cursor)
        try:
            logits = encode_frames(model, [frames[cursor + i][0] for i in range(count)], device)
        except torch.cuda.OutOfMemoryError:
            if count == 1:
                raise
            encode_batch = max(1, count // 2)
            log(f"  encode OOM, retrying with batch {encode_batch}")
            torch.cuda.empty_cache()
            continue
        cache[cursor:cursor + count] = logits
        for offset in range(count):
            gt = np.load(frames[cursor + offset][1], allow_pickle=False)
            gt_cache[cursor + offset] = gt if gt.dtype == np.uint8 else (gt > 0).astype(np.uint8)
        cursor += count
        if cursor == len(frames) or cursor % 256 < count:
            log(f"  encoded {cursor}/{len(frames)}")

    sums = {key: 0.0 for key in SIX}
    used = 0
    empty = 0
    n_windows = len(frames) - WINDOW + 1
    for start in range(0, n_windows, fusion_batch):
        starts = list(range(start, min(start + fusion_batch, n_windows)))
        index = np.asarray(starts, dtype=np.int64)[:, None] + np.arange(WINDOW)[None, :]
        windows = cache[torch.from_numpy(index.reshape(-1))].view(len(starts), WINDOW, 32, 128, 128)
        windows = windows.to(device, non_blocking=True)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            fused, _poses = model.temporal_smoothing(windows)
        for local, frame_index in enumerate(starts):
            readout = frame_index + WINDOW - 1
            gt = torch.from_numpy(gt_cache[readout]).to(device)
            pred = fused[local, WINDOW - 1] > 0
            metrics = six_metrics(gt.bool(), pred, params)
            if metrics is None:
                empty += 1
                continue
            for key in SIX:
                sums[key] += metrics[key]
            used += 1
        del windows, fused
        done = starts[-1] + 1
        if done == n_windows or done % 100 < len(starts):
            cd = sums["cd"] / used if used else float("nan")
            log(f"  {name} {done}/{n_windows} windows  cd={cd:.4f}")

    means = {key: (sums[key] / used if used else float("nan")) for key in SIX}
    return {
        "name": name,
        "n_frames": len(frames),
        "n_readout": n_windows,
        "n_valid": used,
        "n_skipped_empty": empty,
        "n_skipped_prefix": WINDOW - 1,
        **means,
    }


def overall(rows):
    used = sum(row["n_valid"] for row in rows)
    result = {
        "n_frames": sum(row["n_frames"] for row in rows),
        "n_readout": sum(row["n_readout"] for row in rows),
        "n_valid": used,
        "n_skipped_prefix": sum(row["n_skipped_prefix"] for row in rows),
        "n_skipped_empty": sum(row["n_skipped_empty"] for row in rows),
    }
    for key in SIX:
        result[key] = sum(row[key] * row["n_valid"] for row in rows) / used
    return result


def parse_args():
    parser = argparse.ArgumentParser(description="Reproduce the DUAL ColoRadar temporal test")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--encode-batch", type=int, default=16)
    parser.add_argument("--fusion-batch", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main():
    args = parse_args()
    if not WEIGHTS.is_file():
        raise FileNotFoundError(WEIGHTS)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    torch.cuda.set_device(device)

    params = load_axes(args.dataset)
    sequences = list_sequences(args.dataset)
    log(f"weights:    {WEIGHTS}")
    log(f"dataset:    {args.dataset}")
    log(f"sequences:  {len(sequences)}")
    log(f"device:     {torch.cuda.get_device_name(device)}")
    model = load_model(params, device)

    rows = []
    for index, (name, frames) in enumerate(sequences):
        log(f"\n{name}")
        if index == 0:
            check_split_forward(model, [item[0] for item in frames], device)
        row = eval_scene(model, params, device, name, frames, args.encode_batch, args.fusion_batch)
        rows.append(row)
        shown = "  ".join(f"{key}={row[key]:.4f}" for key in SIX)
        log(f"  frames={row['n_frames']} readout={row['n_readout']} valid={row['n_valid']}  {shown}")
        torch.cuda.empty_cache()

    summary = overall(rows)
    payload = {
        "weights": "weights/checkpoint.pth",
        "protocol": "temporal",
        "window": WINDOW,
        "sequences": rows,
        "overall": summary,
        "expected_overall": EXPECTED,
    }
    out = ROOT / "results" / "temporal.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log("\nOVERALL")
    log(
        f"  n_valid={summary['n_valid']}  "
        + "  ".join(f"{key}={summary[key]:.4f}" for key in SIX)
    )
    log(
        "  expected  "
        f"n_valid={EXPECTED['n_valid']}  "
        + "  ".join(f"{key}={EXPECTED[key]:.4f}" for key in SIX)
    )
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
