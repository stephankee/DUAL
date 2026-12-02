import numpy as np
import torch


def spherical_to_cartesian_torch(range_, azimuth, elevation):
    """Torch version of spherical_to_cartesian, kept on the current device."""
    x = range_ * torch.cos(elevation) * torch.cos(azimuth)
    y = range_ * torch.cos(elevation) * torch.sin(azimuth)
    z = range_ * torch.sin(elevation)
    return torch.stack([x, y, z], dim=1)


def cube_to_cartesian_points_torch(binary_cube: torch.Tensor, params):
    """Convert a single [E, R, A] cube to Cartesian point coordinates on GPU.

    This intentionally uses the direct axis order without any flip/reversal.
    GT and prediction are transformed by the same mapping, so the resulting CD/HD
    compares them in a consistent Cartesian space.
    """
    if binary_cube.ndim != 3:
        raise ValueError(
            f"cube_to_cartesian_points_torch expects binary_cube [E,R,A], got {tuple(binary_cube.shape)}"
        )

    device = binary_cube.device
    elev_axis = torch.as_tensor(params['elevation_axis'], device=device, dtype=torch.float32)
    range_axis = torch.as_tensor(params['range_axis'], device=device, dtype=torch.float32)
    azim_axis = torch.as_tensor(params['azimuth_axis'], device=device, dtype=torch.float32)

    nonzero_indices = torch.nonzero(binary_cube, as_tuple=False)
    if nonzero_indices.numel() == 0:
        return binary_cube.new_zeros((0, 3), dtype=torch.float32)

    elevation_values = elev_axis[nonzero_indices[:, 0]]
    range_values = range_axis[nonzero_indices[:, 1]]
    azimuth_values = azim_axis[nonzero_indices[:, 2]]

    return spherical_to_cartesian_torch(range_values, azimuth_values, elevation_values)


def calculate_all_metrics_gpu(
    gt_bin: torch.Tensor,
    pred_bin: torch.Tensor,
    params,
    chunk_size: int = 1024,
) -> dict:
    """GPU 版全量指标: cd/hd/ucd/uhd/cd_2d/hd_2d/pd/pfa，按 batch/time 帧平均。

    gt_bin:   [B, T, E, R, A] float or bool
    pred_bin: [B, T, E, R, A] bool
    Returns dict with float values.

    Metric definitions (matching eval0 conventions):
      cd   = mean(GT→pred) + mean(pred→GT)   bidirectional Chamfer
      hd   = max(max(GT→pred), max(pred→GT)) bidirectional Hausdorff
      ucd  = mean(GT→pred)                   unidirectional (coverage)
      uhd  = max(GT→pred)
      cd_2d / hd_2d  = same but projected to XY plane (BEV)
      pd   = TP / (GT positives)   voxel-level detection probability
      pfa  = FP / (GT negatives)   voxel-level false alarm rate
      f1   = voxel-level F1 score
      fs   = point-cloud F-score at 0.1 m threshold (matches RaUF eval)
             precision_pc = |{p∈pred : d(p,GT)≤ζ}| / |pred|
             recall_pc    = |{q∈GT   : d(q,pred)≤ζ}| / |GT|
             fs = 2*prec*rec / (prec+rec),  ζ=0.1 m
    """
    def _min_dists(src, dst):
        mins = []
        for i in range(0, src.shape[0], chunk_size):
            chunk = src[i:i + chunk_size]
            d = torch.cdist(chunk.float(), dst.float(), p=2)
            mins.append(d.min(dim=1).values)
        return torch.cat(mins, dim=0)

    _zero = {'cd': 0.0, 'hd': 0.0, 'ucd': 0.0, 'uhd': 0.0,
             'cd_2d': 0.0, 'hd_2d': 0.0, 'pd': 0.0, 'pfa': 0.0, 'f1': 0.0, 'fs': 0.0}
    if gt_bin.ndim != 5 or pred_bin.ndim != 5:
        return _zero

    B, T = gt_bin.shape[:2]
    cd_vals, hd_vals, ucd_vals, uhd_vals = [], [], [], []
    cd_2d_vals, hd_2d_vals = [], []
    pd_vals, pfa_vals, f1_vals, fs_vals = [], [], [], []
    _fs_thresh = 0.1  # metres, matching RaUF evaluation

    gt_b = gt_bin.bool()
    pr_b = pred_bin.bool()

    for b in range(B):
        for t in range(T):
            gt_frame = gt_b[b, t]   # [E, R, A]
            pr_frame = pr_b[b, t]

            gt_pos = gt_frame.sum().item()
            pr_pos = pr_frame.sum().item()
            tp = (gt_frame & pr_frame).sum().item()
            fp = pr_pos - tp
            bg = (~gt_frame).sum().item()
            recall = tp / (gt_pos + 1e-9)
            precision = tp / (pr_pos + 1e-9)
            pd_vals.append(recall)
            pfa_vals.append(fp / (bg + 1e-9))
            f1_vals.append(2 * precision * recall / (precision + recall + 1e-9))

            if gt_pos == 0 or pr_pos == 0:
                continue

            gt_pts = cube_to_cartesian_points_torch(gt_frame, params)   # [N, 3]
            pr_pts = cube_to_cartesian_points_torch(pr_frame, params)   # [M, 3]

            # ── 可选: 保存点云 ──────────────────────────────────────────
            _save_dir = params.get('save_pc_dir')
            if _save_dir:
                import os as _os
                _os.makedirs(_save_dir, exist_ok=True)
                _idx = params.get('_save_pc_counter', 0)
                np.save(_os.path.join(_save_dir, f'frame_{_idx:06d}_gt.npy'),
                        gt_pts.cpu().numpy().astype(np.float32))
                np.save(_os.path.join(_save_dir, f'frame_{_idx:06d}_pred.npy'),
                        pr_pts.cpu().numpy().astype(np.float32))
                params['_save_pc_counter'] = _idx + 1
            # ────────────────────────────────────────────────────────────

            d_gt_to_pr = _min_dists(gt_pts, pr_pts)
            d_pr_to_gt = _min_dists(pr_pts, gt_pts)
            cd_vals.append((d_gt_to_pr.mean() + d_pr_to_gt.mean()).item())
            hd_vals.append(max(d_gt_to_pr.max().item(), d_pr_to_gt.max().item()))
            ucd_vals.append(d_gt_to_pr.mean().item())
            uhd_vals.append(d_gt_to_pr.max().item())

            prec_pc = (d_pr_to_gt <= _fs_thresh).float().mean().item()
            rec_pc  = (d_gt_to_pr <= _fs_thresh).float().mean().item()
            fs_vals.append(2 * prec_pc * rec_pc / (prec_pc + rec_pc + 1e-9))

            gt_2d = gt_pts[:, :2]
            pr_2d = pr_pts[:, :2]
            d_gt_2d = _min_dists(gt_2d, pr_2d)
            d_pr_2d = _min_dists(pr_2d, gt_2d)
            cd_2d_vals.append((d_gt_2d.mean() + d_pr_2d.mean()).item())
            hd_2d_vals.append(max(d_gt_2d.max().item(), d_pr_2d.max().item()))

    def _m(lst):
        return float(np.mean(lst)) if lst else 0.0

    return {
        'cd':    _m(cd_vals),
        'hd':    _m(hd_vals),
        'ucd':   _m(ucd_vals),
        'uhd':   _m(uhd_vals),
        'cd_2d': _m(cd_2d_vals),
        'hd_2d': _m(hd_2d_vals),
        'pd':    _m(pd_vals),
        'pfa':   _m(pfa_vals),
        'f1':    _m(f1_vals),
        'fs':    _m(fs_vals),
    }
