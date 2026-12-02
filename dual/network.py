"""
Demo 17 架构核心特点与设计哲学 (Dense Cube Column Reader)
核心特点总结:
1. Dense cube 直读:
    - 直接输入 dense_cube [B, R, A, 32, 2],不走 sparse 点云。
    - channel0=doppler bin index, channel1=energy magnitude, 两个 32 维向量分别编码,再做双向融合。
2. 统一的 2D RA 特征流:
    - ColumnPatternReader 输出 RA 平面 2D feature map [B, 32, R, A]。
    - HMP 仅负责 RA 平面上的横向组织,不再改动特征流顺序。
3. 轻量输出头:
    - Direct-Unet 负责逐帧 3D elevation logits。
    - TS 作为独立模块放在 head 后面,只负责时序平滑。
4. 纯净前向契约:
    - 默认依赖稳定数据契约,不在前向中添加防御式 fallback 分支。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from dual.radar_unet import RadarDirectUnet

OUT_CLASSES = 32  # ColoRadar: E=32 elevation bins
IN_CHANNELS = 32

class ColumnPatternReader(nn.Module):
    """联合 elevation 序列编码器 (v3)。

    输入: dense_cube [B, R, A, 32, 2]  (doppler_bin_index, energy)
    输出: pattern_map [B, R, A, pattern_dim]

    Pipeline:
      1. 预处理: log1p(energy), doppler_bin/(num_doppler_bins-1) → flat joint [N, 64]
      2. score_w Linear(64→32) + softmax   → per-bin 注意力权重 [N, 32]
      3. 加权 energy/doppler 分别投影      → val_e [N,16], val_d [N,16]
      4. gate Linear(64→32) + sigmoid      → 内容自适应门控 [N, 32]
      5. LayerNorm(val * gate)             → pattern_map [N, 32]
    """

    def __init__(self, pattern_dim=32, vec_dim=32):
        super().__init__()
        self.pattern_dim = int(pattern_dim)
        self.vec_dim = int(vec_dim)
        # Current single-chip ADC cubes store shifted Doppler argmax bin index
        # in channel 0, not physical velocity. Normalize 0..127 to 0..1.
        self.doppler_bin_max = 127.0
        flat = 2 * self.vec_dim  # 64 when vec_dim=32

        # per-bin attention: joint context → bin importance scores
        self.score_w = nn.Linear(flat, self.vec_dim, bias=True)

        # attention-weighted value projections (energy and doppler separately)
        self.val_e = nn.Linear(self.vec_dim, self.pattern_dim // 2, bias=False)
        self.val_d = nn.Linear(self.vec_dim, self.pattern_dim // 2, bias=False)

        # content gate from full joint input
        self.gate = nn.Linear(flat, self.pattern_dim, bias=False)

        self.out_norm = nn.LayerNorm(self.pattern_dim)

    def forward(self, dense_cube):
        """
        inputs:  dense_cube [B, R, A, 32, 2]
        returns: pattern_map [B, R, A, pattern_dim]
        """
        B, R, A, V, _ = dense_cube.shape
        N = B * R * A

        # 1) 预处理
        e = torch.log1p(dense_cube[..., 1].clamp_min(0.0)).reshape(N, V)               # [N, 32]
        d = (dense_cube[..., 0].clamp(0.0, self.doppler_bin_max) / self.doppler_bin_max).reshape(N, V)  # [N, 32] → [0,1]
        ed = torch.cat([e, d], dim=-1)                                                  # [N, 64]

        # 2) per-bin attention score from joint context
        score = torch.softmax(self.score_w(ed), dim=-1)                                 # [N, 32]

        # 3) attention-weighted value: score 决定从哪些 bin 提取信息
        v_e = self.val_e(score * e)                                                      # [N, 16]
        v_d = self.val_d(score * d)                                                      # [N, 16]
        val = torch.cat([v_e, v_d], dim=-1)                                              # [N, 32]

        # 4) content gate: 全联合上下文决定各维度置信度
        gate = torch.sigmoid(self.gate(ed))                                              # [N, 32]

        # 5) gated output + norm
        out = self.out_norm(val * gate)                                                  # [N, 32]
        return out.reshape(B, R, A, self.pattern_dim)

class RadarFrontEnd2D(nn.Module):
    """dense 雷达前端：输出 32-channel RA pattern map。"""

    def __init__(self, dense_shape=(128, 128, 32, 2), pattern_ch=IN_CHANNELS):
        super().__init__()

        self.elevation_bins = int(dense_shape[2])
        self.pattern_reader = ColumnPatternReader(pattern_dim=pattern_ch, vec_dim=self.elevation_bins)

    def forward(self, dense_cube_frame):
        pattern_map = self.pattern_reader(dense_cube_frame)
        feature_map = pattern_map.permute(0, 3, 1, 2).contiguous()
        return feature_map

class DopplerEgoMotionEstimator(nn.Module):
    """Estimate one global [dx, dy, dpsi] ego-motion vector from paired RA pattern differences.

    Inputs:
        target_pattern: [B, C, R, A]
        source_pattern: [B, C, R, A]

    Output:
        motion_coeff:   [B, 3] = [dx, dy, dpsi]
    """

    def __init__(self, feature_dim=IN_CHANNELS, dx_max=5.0, dy_max=5.0, dyaw_max_deg=50.0):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.dx_max = float(dx_max)
        self.dy_max = float(dy_max)
        self.dyaw_max = math.radians(float(dyaw_max_deg))
        hidden = 32

        pair_channels = self.feature_dim * 2 + 1

        self.encoder = nn.Sequential(
            nn.Conv2d(pair_channels, hidden, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.AvgPool2d(kernel_size=4, stride=4),
            nn.Conv2d(hidden, hidden, kernel_size=7, padding=3, groups=hidden, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=1, bias=True),
            nn.GELU(),
        )

        self.translation_head = nn.Sequential(
            nn.Linear(hidden * 4, hidden, bias=True),
            nn.GELU(),
            nn.Linear(hidden, 2, bias=True),
        )
        self.rotation_head = nn.Sequential(
            nn.Linear(hidden * 4, hidden, bias=True),
            nn.GELU(),
            nn.Linear(hidden, 1, bias=True),
        )
        nn.init.zeros_(self.translation_head[-1].weight)
        nn.init.zeros_(self.translation_head[-1].bias)
        nn.init.zeros_(self.rotation_head[-1].weight)
        nn.init.zeros_(self.rotation_head[-1].bias)

    @staticmethod
    def _pool_feature(feature):
        pooled_avg = feature.mean(dim=(-2, -1))
        pooled_max = feature.amax(dim=(-2, -1))
        range_coord = torch.linspace(
            -1.0, 1.0, feature.shape[-2],
            device=feature.device,
            dtype=feature.dtype,
        ).view(1, 1, -1, 1)
        azimuth_coord = torch.linspace(
            -1.0, 1.0, feature.shape[-1],
            device=feature.device,
            dtype=feature.dtype,
        ).view(1, 1, 1, -1)
        range_moment = (feature * range_coord).mean(dim=(-2, -1))
        azimuth_moment = (feature * azimuth_coord).mean(dim=(-2, -1))
        return torch.cat([pooled_avg, pooled_max, range_moment, azimuth_moment], dim=1)

    def forward(self, target_pattern, source_pattern):
        target_float = target_pattern.float()
        source_float = source_pattern.float()
        diff_pattern = source_float - target_float
        abs_diff_pattern = diff_pattern.abs()
        corr_pattern = (target_float * source_float).mean(dim=1, keepdim=True)
        pair_input = torch.cat([diff_pattern, abs_diff_pattern, corr_pattern], dim=1)

        hidden_feat = self.encoder(pair_input)
        pooled = self._pool_feature(hidden_feat)

        raw_translation = self.translation_head(pooled)
        raw_rotation = self.rotation_head(pooled).squeeze(1)
        motion_coeff = torch.stack([
            torch.tanh(raw_translation[:, 0]) * self.dx_max,
            torch.tanh(raw_translation[:, 1]) * self.dy_max,
            torch.tanh(raw_rotation) * self.dyaw_max,
        ], dim=1)
        return motion_coeff.to(dtype=target_pattern.dtype)

class AdaptiveTemporalFusion(nn.Module):
    """Doppler-guided temporal fusion with supervised ego-motion prediction."""

    def __init__(self, params, channels=OUT_CLASSES, pattern_dim=IN_CHANNELS, dx_max=5.0, dy_max=5.0, dyaw_max_deg=50.0):
        super().__init__()

        base_range_axis = torch.as_tensor(params["range_axis"], dtype=torch.float32)
        base_azimuth_axis = torch.as_tensor(params["azimuth_axis"], dtype=torch.float32)
        self.register_buffer("range_axis", base_range_axis)
        self.register_buffer("azimuth_axis", base_azimuth_axis)

        # The generated single-chip axis starts at range 0. At predicted zero
        # motion, atan2(0, 0) has undefined gradients for that row, so use a
        # small physical bin-center radius only for the TS sampling grid.
        safe_range_axis = base_range_axis.clone()
        if safe_range_axis.numel() > 0 and float(safe_range_axis[0]) <= 0.0:
            if safe_range_axis.numel() > 1:
                safe_range_axis[0] = max(float(safe_range_axis[1]) * 0.5, 1e-4)
            else:
                safe_range_axis[0] = 1e-4

        ra_range = safe_range_axis.view(-1, 1)
        ra_azimuth = base_azimuth_axis.view(1, -1)
        self.register_buffer("ra_x", ra_range * torch.cos(ra_azimuth))
        self.register_buffer("ra_y", ra_range * torch.sin(ra_azimuth))

        self.motion_estimator = DopplerEgoMotionEstimator(feature_dim=pattern_dim, dx_max=dx_max, dy_max=dy_max, dyaw_max_deg=dyaw_max_deg)

        self.pose_translation_log_var = nn.Parameter(torch.tensor(0.0))
        self.pose_rotation_log_var = nn.Parameter(torch.tensor(0.0))

        score_channels = channels * 3
        self.score_net = nn.Sequential(
            nn.Conv2d(score_channels, channels, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(channels, 1, kernel_size=1, bias=True),
        )
        self.gamma = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _axis_to_normalized_index(values, axis):
        upper = torch.searchsorted(axis, values.contiguous(), right=False)
        upper = upper.clamp(1, axis.numel() - 1)
        lower = upper - 1
        axis_lower = axis[lower]
        axis_upper = axis[upper]
        fraction = (values - axis_lower) / (axis_upper - axis_lower).clamp_min(1e-6)
        index = lower.to(values.dtype) + fraction
        return 2.0 * index / float(axis.numel() - 1) - 1.0

    @staticmethod
    def _wrap_angle(angle):
        return torch.atan2(torch.sin(angle), torch.cos(angle))

    def _pose_sample_grid(self, rel_pose_source_to_target):
        dx = rel_pose_source_to_target[:, 0].view(-1, 1, 1)
        dy = rel_pose_source_to_target[:, 1].view(-1, 1, 1)
        dyaw = rel_pose_source_to_target[:, 2].view(-1, 1, 1)
        cos_yaw = torch.cos(dyaw)
        sin_yaw = torch.sin(dyaw)

        target_x = self.ra_x.unsqueeze(0)
        target_y = self.ra_y.unsqueeze(0)
        source_x = cos_yaw * target_x - sin_yaw * target_y + dx
        source_y = sin_yaw * target_x + cos_yaw * target_y + dy
        source_range = torch.sqrt(source_x.square() + source_y.square()).clamp_min(1e-4)
        source_azimuth = torch.atan2(source_y, source_x)

        grid_range = self._axis_to_normalized_index(source_range, self.range_axis)
        grid_azimuth = self._axis_to_normalized_index(source_azimuth, self.azimuth_axis)
        sample_grid = torch.stack([grid_azimuth, grid_range], dim=-1)
        valid = (
            (grid_range >= -1.0) & (grid_range <= 1.0) &
            (grid_azimuth >= -1.0) & (grid_azimuth <= 1.0)
        )
        return sample_grid, valid

    def _sample_source(self, source_feature, rel_pose_source_to_target):
        sample_grid, valid = self._pose_sample_grid(rel_pose_source_to_target)
        warped = F.grid_sample(
            source_feature.float(),
            sample_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        return warped.to(source_feature.dtype), valid

    def _pair_score(self, target_feature, source_feature, valid_mask):
        score_input = torch.cat([
            target_feature.float(),
            source_feature.float(),
            (source_feature - target_feature).float(),
        ], dim=1)
        score = self.score_net(score_input)
        return score.masked_fill(~valid_mask.unsqueeze(1), -1e4)

    def supervised_pose_loss(self, pred_rel_poses, gt_rel_poses):
        """SE(2) adaptation of the uncertainty-weighted pose regression loss from Kendall & Cipolla (CVPR 2017)."""
        _, T, _, _ = pred_rel_poses.shape
        gt_rel_poses = gt_rel_poses.to(device=pred_rel_poses.device, dtype=torch.float32)
        pair_mask = ~torch.eye(T, device=pred_rel_poses.device, dtype=torch.bool)
        pred_pairs = pred_rel_poses[:, pair_mask].float()
        gt_pairs = gt_rel_poses[:, pair_mask]

        translation_delta = pred_pairs[..., :2] - gt_pairs[..., :2]
        translation_error = torch.linalg.vector_norm(translation_delta, dim=-1)
        rotation_error = self._wrap_angle(pred_pairs[..., 2] - gt_pairs[..., 2]).abs()

        translation_loss = translation_error.mean()
        rotation_loss = rotation_error.mean()
        pose_loss = (
            torch.exp(-self.pose_translation_log_var) * translation_loss + self.pose_translation_log_var +
            torch.exp(-self.pose_rotation_log_var) * rotation_loss + self.pose_rotation_log_var
        )
        return pose_loss, {
            "translation_loss": translation_loss.detach(),
            "rotation_loss": rotation_loss.detach()
        }

    @staticmethod
    def compute_span1_pose_error(pred_rel_poses, gt_rel_poses):
        """Compute translation / rotation error for consecutive frame pairs only (span=1).

        Args:
            pred_rel_poses: [B, T, T, 3]  predicted relative poses
            gt_rel_poses:    [B, T, T, 3]  ground-truth relative poses

        Returns:
            dict with 'translation_error', 'rotation_error' (scalar tensors, detached).
        """
        _, T, _, _ = pred_rel_poses.shape
        if T < 2:
            dev = pred_rel_poses.device
            return {'translation_error': torch.tensor(0.0, device=dev),
                    'rotation_error': torch.tensor(0.0, device=dev)}

        gt_rel_poses = gt_rel_poses.to(device=pred_rel_poses.device, dtype=torch.float32)

        # pick pairs (i, i+1) for i = 0 .. T-2
        idx0 = torch.arange(T - 1, device=pred_rel_poses.device)
        idx1 = torch.arange(1, T, device=pred_rel_poses.device)
        span1_pred = pred_rel_poses[:, idx0, idx1]          # [B, T-1, 3]
        span1_gt   = gt_rel_poses[:, idx0, idx1]            # [B, T-1, 3]

        trans_delta = span1_pred[..., :2].float() - span1_gt[..., :2]
        translation_error = torch.linalg.vector_norm(trans_delta, dim=-1).mean()

        rot_delta = AdaptiveTemporalFusion._wrap_angle(
            span1_pred[..., 2].float() - span1_gt[..., 2]
        )
        rotation_error = rot_delta.abs().mean()

        return {
            'translation_error': translation_error.detach(),
            'rotation_error': rotation_error.detach(),
        }

    @staticmethod
    def _invert_se2(pose: torch.Tensor) -> torch.Tensor:
        """SE(2) inverse for body-frame relative poses (dx, dy, dyaw).

        Given pose[target_idx][source_idx] = (dx, dy, dyaw) expressed in
        the source body frame, returns pose[source_idx][target_idx] expressed
        in the target body frame:

            inv_dx   = -(cos(dyaw)*dx + sin(dyaw)*dy)
            inv_dy   =   sin(dyaw)*dx - cos(dyaw)*dy
            inv_dyaw = -dyaw
        """
        dx, dy, dyaw = pose[:, 0], pose[:, 1], pose[:, 2]
        cos_d, sin_d = torch.cos(dyaw), torch.sin(dyaw)
        return torch.stack([
            -(cos_d * dx + sin_d * dy),
              sin_d * dx - cos_d * dy,
            -dyaw,
        ], dim=1)

    def forward(self, x):
        B, T, C, R, A = x.shape
        gamma = torch.tanh(self.gamma).to(device=x.device, dtype=x.dtype)

        # Pre-compute upper-triangle poses only (T*(T-1)/2 estimator calls).
        # Lower triangle is derived by exact SE(2) inversion, enforcing geometric
        # consistency: pred_pose[j][i] == inverse(pred_pose[i][j]).
        pred_pose_full = torch.zeros((B, T, T, 3), device=x.device, dtype=x.dtype)
        for i in range(T):
            for j in range(i + 1, T):
                pose_ij = self.motion_estimator(
                    target_pattern=x[:, i],
                    source_pattern=x[:, j],
                )
                pred_pose_full[:, i, j] = pose_ij
                pred_pose_full[:, j, i] = self._invert_se2(pose_ij)

        fused_frames = []
        for target_idx in range(T):
            target_feature = x[:, target_idx]
            source_features = []
            source_scores = []

            for source_idx in range(T):
                if source_idx == target_idx:
                    source_feature = target_feature
                    rel_pose = pred_pose_full[:, target_idx, source_idx]  # zeros
                    valid_mask = torch.ones((B, R, A), device=x.device, dtype=torch.bool)
                else:
                    rel_pose = pred_pose_full[:, target_idx, source_idx]
                    source_feature, valid_mask = self._sample_source(x[:, source_idx], self._invert_se2(rel_pose))

                source_features.append(source_feature)
                source_scores.append(
                    self._pair_score(target_feature, source_feature, valid_mask)
                )

            stacked_features = torch.stack(source_features, dim=1)
            stacked_scores = torch.stack(source_scores, dim=1)
            source_weights = torch.softmax(stacked_scores, dim=1).to(dtype=x.dtype)
            fused_feature = (source_weights * stacked_features).sum(dim=1)
            fused_frames.append(target_feature + gamma * (fused_feature - target_feature))

        fused = torch.stack(fused_frames, dim=1)
        return fused, pred_pose_full

class NeuralNetworkRadarDetectorDANN(pl.LightningModule):
    """主网络: dense 前端 + direct Unet + TES。类名沿用历史命名, 当前版本不包含域对抗。
    输入契约: dense_cube 必须是 [B, T, R=128, A=128, E=32, 2]。
    当前训练监督: 3D elevation 主损失。
    """

    def __init__(self, arch=None, encoder_name=None, params=None, out_classes=OUT_CLASSES, seg_lr: float = 0.001, **kwargs):
        super().__init__()
        self.save_hyperparameters()
        decoder_channels = tuple(kwargs.pop("decoder_channels", (128, 96, 64, 32)))
        encoder_depth = int(kwargs.pop("encoder_depth", 4))
        drop_path_rate = float(kwargs.pop("drop_path_rate", 0.0))
        params = params or {}
        adaptive_sampler_dx_max = float(kwargs.pop("adaptive_sampler_dx_max", params.get("adaptive_sampler_dx_max", 5.0)))
        adaptive_sampler_dy_max = float(kwargs.pop("adaptive_sampler_dy_max", params.get("adaptive_sampler_dy_max", 5.0)))
        adaptive_sampler_dyaw_max_deg = float(kwargs.pop("adaptive_sampler_dyaw_max_deg", params.get("adaptive_sampler_dyaw_max_deg", 50.0)))
        use_neighbour_attn = bool(kwargs.pop("use_neighbour_attn", True))
        use_grid_attn = bool(kwargs.pop("use_grid_attn", True))
        if kwargs:
            raise TypeError(f"Unsupported direct model kwargs: {sorted(kwargs)}")

        self.DopplerReducer = RadarFrontEnd2D(dense_shape=(128, 128, 32, 2))
        self.segmodel = RadarDirectUnet(
            in_channels=IN_CHANNELS,
            classes=out_classes,
            encoder_depth=encoder_depth,
            decoder_channels=decoder_channels,
            drop_path_rate=drop_path_rate,
            use_neighbour_attn=use_neighbour_attn,
            use_grid_attn=use_grid_attn,
        )

        self.temporal_smoothing = AdaptiveTemporalFusion(
            params=params,
            channels=out_classes,
            pattern_dim=IN_CHANNELS,
            dx_max=adaptive_sampler_dx_max,
            dy_max=adaptive_sampler_dy_max,
            dyaw_max_deg=adaptive_sampler_dyaw_max_deg,
        )

        self.seg_lr = float(seg_lr)
        self.weight_decay = float(params.get("weight_decay", 0.05))
        self.motion_loss_weight = float(params.get("motion_loss_weight", 1.5e-4))
        self.params = params
        self.val_metrics_mode = str(self.params.get("val_metrics_mode", "full")).lower()

    def forward(self, dense_cube):
        """
        Args:
            dense_cube: [B, T, R=128, A=128, E=32, 2] dense RAED cube

        Returns:
            RAE_Cube: [B, T, E=32, R=128, A=128] logits in each frame's own RA coordinates
            pred_rel_poses: [B, T, T, 3]
        """

        batch_size, num_frames = dense_cube.shape[:2]

        # 1. BxT 合并后在 RadarFrontEnd 内完成: DenseCubeColumnEncoder -> HMP。
        pattern_feats = self.DopplerReducer(dense_cube.flatten(0, 1))

        # 2. 所有帧并行送入 direct Unet，内部完成 encoder / decoder / head。
        masks = self.segmodel(pattern_feats)                                # [B*T, C, R, A]
        RAE_Cube, pred_rel_poses = self.temporal_smoothing(
            masks.view(batch_size, num_frames, *masks.shape[1:]),
        )
        return RAE_Cube, pred_rel_poses
