"""Direct radar MaxViT-Unet — v16.

NA + grid partition attention with SwiGLU FFN.
"""

from dataclasses import dataclass
from functools import partial
import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.base import SegmentationHead, SegmentationModel
from timm.models import maxxvit as timm_maxxvit
from dual.decoder import UnetDecoder


_RADAR_EMBED_DIM = (32, 64, 96, 128)
_RADAR_DEPTHS = (2, 2, 1, 1)
_RADAR_GRID_SIZE = (8, 8)
_RADAR_BLOCK_BRANCH_WINDOWS = ((3, 11), (11, 3))


@dataclass(frozen=True)
class RadarTransformerCfg:
    dim_head: int = 16
    head_first: bool = True
    attn_bias: bool = True
    grid_size: Tuple[int, int] = _RADAR_GRID_SIZE
    norm_layer: str = "layernorm2d"
    norm_layer_cl: str = "layernorm"
    norm_eps: float = 1e-6


_RADAR_TRANSFORMER_CFG = RadarTransformerCfg()

# ---------------------------------------------------------------------------
# FFN
# ---------------------------------------------------------------------------
def _make_divisible(v: int, divisor: int = 8) -> int:
    return int((v + divisor - 1) // divisor * divisor)

class RadarAFBOFfn(nn.Module):
    """AFBO-style FFN for radar MaxViT (NHWC).

    Input/Output:
        x: [B, H, W, C] or [..., C]
    Design:
        - Content branch: C -> hidden
        - Low-rank stat branch: C -> rank -> shared group modulation
        - Bilinear-style modulation: u * (1 + tanh(m))
        - Output: hidden -> C

    Recommended default:
        hidden_ratio = 2.0
        rank_ratio   = 0.25
        groups       = 4
    """

    def __init__(
        self,
        in_features: int,
        hidden_ratio: float = 2.0,
        rank_ratio: float = 0.25,
        groups: int = 4,
        act_layer=nn.GELU,
        drop: float = 0.0,
    ):
        super().__init__()
        if in_features <= 0:
            raise ValueError("in_features must be > 0")
        if hidden_ratio <= 0:
            raise ValueError("hidden_ratio must be > 0")
        if rank_ratio <= 0:
            raise ValueError("rank_ratio must be > 0")
        if groups <= 0:
            raise ValueError("groups must be > 0")

        self.in_features = int(in_features)
        self.hidden_features = _make_divisible(int(self.in_features * hidden_ratio), 8)
        self.rank_features = max(8, _make_divisible(int(self.in_features * rank_ratio), 8))
        self.groups = int(groups)

        if self.hidden_features % self.groups != 0:
            raise ValueError(
                f"hidden_features={self.hidden_features} must be divisible by groups={self.groups}"
            )

        self.group_hidden = self.hidden_features // self.groups

        # Content branch: C -> H
        self.fc_content = nn.Linear(self.in_features, self.hidden_features, bias=True)

        # Low-rank stat branch: C -> R
        self.fc_stat = nn.Linear(self.in_features, self.rank_features, bias=True)

        # Shared low-rank template: R -> H/G, then expanded to all groups.
        self.rank_to_group = nn.Parameter(torch.empty(self.rank_features, self.group_hidden))

        # Group-wise affine modulation.
        self.group_scale = nn.Parameter(torch.ones(self.groups, self.group_hidden))
        self.group_bias = nn.Parameter(torch.zeros(self.groups, self.group_hidden))

        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc_out = nn.Linear(self.hidden_features, self.in_features, bias=True)
        self.drop2 = nn.Dropout(drop)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.rank_to_group, std=0.02)
        nn.init.ones_(self.group_scale)
        nn.init.zeros_(self.group_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., C]
        u = self.act(self.fc_content(x))
        s = self.fc_stat(x)

        # Shared low-rank expansion: [..., R] x [R, H/G] -> [..., H/G]
        g = torch.einsum('...r,rm->...m', s, self.rank_to_group)

        # Broadcast to hidden groups with light group-wise modulation.
        g = g.unsqueeze(-2) * self.group_scale + self.group_bias
        g = g.reshape(*x.shape[:-1], self.hidden_features)

        # AFBO-style bilinear modulation.
        z = u * (1.0 + torch.tanh(g))

        z = self.drop1(z)
        z = self.fc_out(z)
        z = self.drop2(z)
        return z

# ---------------------------------------------------------------------------
# Lightweight dwconv FFN for NA blocks
# ---------------------------------------------------------------------------

class RadarDwconvFfn(nn.Module):
    """Depthwise-conv FFN for NA (block) partition (NHWC).

    C -> expand -> dwconv(3x3) -> act -> C
    Matches the local nature of NA; cheaper than AFBO.
    """

    def __init__(
        self,
        in_features: int,
        hidden_ratio: float = 2.0,
        act_layer=nn.GELU,
        drop: float = 0.0,
    ):
        super().__init__()
        hidden = _make_divisible(int(in_features * hidden_ratio), 8)
        self.fc1 = nn.Linear(in_features, hidden, bias=True)
        self.dwconv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=True)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden, in_features, bias=True)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, W, C]
        x = self.fc1(x)
        x = self.dwconv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1).contiguous()
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


# ---------------------------------------------------------------------------
# Grid attention components
# ---------------------------------------------------------------------------

class GridAttentionBias(nn.Module):
    """Combined positional + content bias for grid attention.

    Position component: anisotropic row/col relative position bias (content-independent).
    Content component: dwconv → rank-1 pair bias (content-dependent).
    """

    def __init__(self, dim: int, partition_size: Tuple[int, int], num_heads: int):
        super().__init__()
        self.num_heads = int(num_heads)
        self.partition_size = (int(partition_size[0]), int(partition_size[1]))

        # --- position bias ---
        wh, ww = self.partition_size
        self.row_bias = nn.Parameter(torch.zeros(self.num_heads, 2 * wh - 1))
        self.col_bias = nn.Parameter(torch.zeros(self.num_heads, 2 * ww - 1))

        coords_r = torch.arange(wh)
        coords_a = torch.arange(ww)
        coords = torch.stack(torch.meshgrid(coords_r, coords_a, indexing="ij")).reshape(2, -1)
        rel = coords[:, :, None] - coords[:, None, :]
        self.register_buffer("row_index", rel[0] + wh - 1, persistent=False)
        self.register_buffer("col_index", rel[1] + ww - 1, persistent=False)

        # --- content bias ---
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        self.src_proj = nn.Linear(dim, num_heads, bias=False)
        self.tgt_proj = nn.Linear(dim, num_heads, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # position bias: (1, H, N, N)
        row = self.row_bias[:, self.row_index]
        col = self.col_bias[:, self.col_index]
        pos_bias = (row + col).unsqueeze(0)

        # content bias: (P, H, N, N)
        ctx = self.dwconv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        tokens = timm_maxxvit.grid_partition(ctx, self.partition_size)
        num_partitions = tokens.shape[0]
        tokens = tokens.reshape(num_partitions, -1, tokens.shape[-1])
        src = self.src_proj(tokens)
        tgt = self.tgt_proj(tokens)
        ctx_bias = (src.unsqueeze(2) + tgt.unsqueeze(1)).permute(0, 3, 1, 2).contiguous()

        return pos_bias + ctx_bias


# ---------------------------------------------------------------------------
# Neighborhood attention (block branch)
# ---------------------------------------------------------------------------

class RadarNeighborhoodAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        cfg: RadarTransformerCfg,
        branch_windows: Tuple[Tuple[int, int], Tuple[int, int]] = _RADAR_BLOCK_BRANCH_WINDOWS,
    ):
        super().__init__()
        self.dim = int(dim)
        self.branch_windows = tuple((int(h), int(w)) for h, w in branch_windows)

        if len(self.branch_windows) != 2:
            raise ValueError(f"Radar block NA expects exactly 2 directional branches, got {len(self.branch_windows)}")
        for window in self.branch_windows:
            if window[0] <= 0 or window[1] <= 0:
                raise ValueError(f"Invalid neighborhood window size: {window}")
            if window[0] % 2 != 1 or window[1] % 2 != 1:
                raise ValueError(f"Radar block NA expects odd window sizes, got {window}")

        block_dim_head = int(cfg.dim_head)
        if block_dim_head <= 0:
            raise ValueError(f"dim_head must be > 0, got {cfg.dim_head}")
        if self.dim % block_dim_head != 0:
            raise ValueError(f"dim={self.dim} must be divisible by dim_head={block_dim_head}")

        self.num_heads = self.dim // block_dim_head

        if self.num_heads < 2:
            raise ValueError("RadarNeighborhoodAttention requires num_heads >= 2")
        if self.num_heads % 2 != 0:
            raise ValueError("RadarNeighborhoodAttention requires even num_heads for the two directional branches")

        self.head_dim = self.dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.branch_heads = (self.num_heads // 2, self.num_heads - self.num_heads // 2)

        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=cfg.attn_bias)
        self.proj = nn.Linear(self.dim, self.dim, bias=True)

        self.rel_pos_bias = nn.ParameterList([
            nn.Parameter(torch.zeros(self.branch_heads[i], self.branch_windows[i][0], self.branch_windows[i][1]))
            for i in range(2)
        ])
        self._mask_cache: dict[tuple[int, int, int, int, str, int], torch.Tensor] = {}

    def _get_valid_mask(
        self,
        h: int,
        w: int,
        device: torch.device,
        window_size: Tuple[int, int],
    ) -> torch.Tensor:
        key = (
            int(h),
            int(w),
            int(window_size[0]),
            int(window_size[1]),
            str(device.type),
            int(device.index) if device.index is not None else -1,
        )
        mask = self._mask_cache.get(key)
        if mask is not None:
            return mask

        pad_h = int(window_size[0]) // 2
        pad_w = int(window_size[1]) // 2
        row_offsets = torch.arange(-pad_h, pad_h + 1, device=device)
        col_offsets = torch.arange(-pad_w, pad_w + 1, device=device)
        rows = torch.arange(h, device=device)
        cols = torch.arange(w, device=device)
        valid_rows = (rows[:, None] + row_offsets[None, :] >= 0) & (rows[:, None] + row_offsets[None, :] < h)
        valid_cols = (cols[:, None] + col_offsets[None, :] >= 0) & (cols[:, None] + col_offsets[None, :] < w)
        mask = (valid_rows[:, None, :, None] & valid_cols[None, :, None, :]).unsqueeze(0).unsqueeze(0)
        self._mask_cache[key] = mask
        return mask

    def _branch_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        window_size: Tuple[int, int],
        rel_pos_bias: torch.Tensor,
    ) -> torch.Tensor:
        bsz, heads, _, h, w = q.shape
        pad_h = int(window_size[0]) // 2
        pad_w = int(window_size[1]) // 2

        k = F.pad(k, (pad_w, pad_w, pad_h, pad_h))
        v = F.pad(v, (pad_w, pad_w, pad_h, pad_h))
        k = k.unfold(3, window_size[0], 1).unfold(4, window_size[1], 1)
        v = v.unfold(3, window_size[0], 1).unfold(4, window_size[1], 1)

        attn = torch.einsum("bndhw,bndhwij->bnhwij", q, k)
        attn = attn + rel_pos_bias.view(1, heads, 1, 1, window_size[0], window_size[1]).to(
            dtype=attn.dtype,
            device=attn.device,
        )

        valid = self._get_valid_mask(h, w, q.device, window_size)
        attn = attn.masked_fill(~valid, torch.finfo(attn.dtype).min)
        attn = attn.reshape(bsz, heads, h, w, window_size[0] * window_size[1])
        attn = attn.softmax(dim=-1)
        attn = attn.reshape(bsz, heads, h, w, window_size[0], window_size[1])
        return torch.einsum("bnhwij,bndhwij->bndhw", attn, v)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, h, w, _ = x.shape
        qkv = self.qkv(x).view(bsz, h, w, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=3)

        q = q.permute(0, 3, 4, 1, 2) * self.scale
        k = k.permute(0, 3, 4, 1, 2)
        v = v.permute(0, 3, 4, 1, 2)

        q_0, q_1 = torch.split(q, self.branch_heads, dim=1)
        k_0, k_1 = torch.split(k, self.branch_heads, dim=1)
        v_0, v_1 = torch.split(v, self.branch_heads, dim=1)

        out_0 = self._branch_attention(q_0, k_0, v_0, self.branch_windows[0], self.rel_pos_bias[0])
        out_1 = self._branch_attention(q_1, k_1, v_1, self.branch_windows[1], self.rel_pos_bias[1])

        out = torch.cat([out_0, out_1], dim=1)
        out = out.permute(0, 3, 4, 1, 2).contiguous().reshape(bsz, h, w, self.dim)
        return self.proj(out)


# ---------------------------------------------------------------------------
# Partition attention block
# ---------------------------------------------------------------------------

class RadarPartitionAttentionCl(nn.Module):
    def __init__(
        self,
        dim: int,
        partition_type: str = "block",
        cfg: RadarTransformerCfg = _RADAR_TRANSFORMER_CFG,
        drop_path: float = 0.0,
    ):
        super().__init__()
        norm_layer = partial(timm_maxxvit.get_norm_layer(cfg.norm_layer_cl), eps=cfg.norm_eps)

        self.partition_block = partition_type == "block"
        self.partition_size = None if self.partition_block else timm_maxxvit.to_2tuple(cfg.grid_size)

        self.norm1 = norm_layer(dim)
        if self.partition_block:
            self.block_attn = RadarNeighborhoodAttention(dim, cfg)
            self.attn = None
            self.grid_bias = None
        else:
            self.block_attn = None
            self.attn = timm_maxxvit.AttentionCl(
                dim,
                dim,
                dim_head=cfg.dim_head,
                bias=cfg.attn_bias,
                head_first=cfg.head_first,
                rel_pos_cls=None,
            )
            self.grid_bias = GridAttentionBias(dim, self.partition_size, self.attn.num_heads)

        self.drop_path1 = timm_maxxvit.DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.ffn = RadarDwconvFfn(in_features=dim) if self.partition_block else RadarAFBOFfn(in_features=dim)
        self.drop_path2 = timm_maxxvit.DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def _partition_attn(self, x: torch.Tensor) -> torch.Tensor:
        img_size = x.shape[1:3]
        if self.partition_block:
            return self.block_attn(x)

        partitioned = timm_maxxvit.grid_partition(x, self.partition_size)
        shared_rel_pos = self.grid_bias(x).to(dtype=x.dtype, device=x.device)
        partitioned = self.attn(partitioned, shared_rel_pos=shared_rel_pos)
        return timm_maxxvit.grid_reverse(partitioned, self.partition_size, img_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self._partition_attn(self.norm1(x)))
        x = x + self.drop_path2(self.ffn(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# Stage / transition / encoder / decoder (unchanged from v1)
# ---------------------------------------------------------------------------

class RadarAttentionStage(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        transformer_cfg: RadarTransformerCfg,
        drop_path: float | Tuple[float, ...] = 0.0,
        use_neighbour_attn: bool = True,
        use_grid_attn: bool = True,
    ):
        super().__init__()
        drop_path = timm_maxxvit.extend_tuple(drop_path, depth)
        blocks = []
        for i in range(depth):
            blocks.append(
                RadarPartitionAttentionCl(
                    dim=dim,
                    partition_type="block",
                    cfg=transformer_cfg,
                    drop_path=float(drop_path[i]),
                ) if use_neighbour_attn else nn.Identity()
            )
            blocks.append(
                RadarPartitionAttentionCl(
                    dim=dim,
                    partition_type="grid",
                    cfg=transformer_cfg,
                    drop_path=float(drop_path[i]),
                ) if use_grid_attn else nn.Identity()
            )
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.blocks(x)
        return x.permute(0, 3, 1, 2).contiguous()


class RadarStageTransition(nn.Module):
    def __init__(
        self,
        in_chs: int,
        out_chs: int,
        cfg: RadarTransformerCfg,
    ):
        super().__init__()

        self.in_chs = int(in_chs)
        self.out_chs = int(out_chs)
        mid_chs = 4 * self.in_chs
        norm_layer = partial(timm_maxxvit.get_norm_layer(cfg.norm_layer), eps=cfg.norm_eps)
        self.norm = norm_layer(mid_chs)
        self.reembed = nn.Linear(mid_chs, self.out_chs, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.pixel_unshuffle(x, 2)
        z = self.norm(z)
        z = z.permute(0, 2, 3, 1).contiguous()
        y = self.reembed(z)
        return y.permute(0, 3, 1, 2).contiguous()


class RadarMaxVitEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        depth: int = 4,
        drop_path_rate: float = 0.0,
        use_neighbour_attn: bool = True,
        use_grid_attn: bool = True,
    ):
        super().__init__()
        self._depth = int(depth)
        if self._depth < 1 or self._depth > len(_RADAR_EMBED_DIM):
            raise ValueError(f"depth must be in [1, {len(_RADAR_EMBED_DIM)}], got {depth}")

        transformer_cfg = _RADAR_TRANSFORMER_CFG
        embed_dim = tuple(int(v) for v in _RADAR_EMBED_DIM[: self._depth])
        depths = tuple(int(v) for v in _RADAR_DEPTHS[: self._depth])
        dpr = timm_maxxvit.calculate_drop_path_rates(float(drop_path_rate), depths, stagewise=True)

        self.transitions = nn.ModuleList()
        self.attention_stages = nn.ModuleList()
        in_chs = int(in_channels)
        for idx, out_chs in enumerate(embed_dim):
            self.transitions.append(
                RadarStageTransition(
                    in_chs=in_chs,
                    out_chs=out_chs,
                    cfg=transformer_cfg,
                )
            )
            self.attention_stages.append(
                RadarAttentionStage(
                    dim=out_chs,
                    depth=depths[idx],
                    transformer_cfg=transformer_cfg,
                    drop_path=dpr[idx],
                    use_neighbour_attn=use_neighbour_attn,
                    use_grid_attn=use_grid_attn,
                )
            )
            in_chs = out_chs

        self._out_channels = tuple([int(in_channels)] + list(embed_dim))
        self._output_stride = 2 ** self._depth

    @property
    def out_channels(self) -> tuple[int, ...]:
        return self._out_channels

    @property
    def output_stride(self) -> int:
        return self._output_stride

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = [x]
        for transition, stage in zip(self.transitions, self.attention_stages):
            x = transition(x)
            x = stage(x)
            features.append(x)
        return features


class RadarDirectUnet(SegmentationModel):
    def __init__(
        self,
        in_channels: int,
        classes: int,
        encoder_depth: int = 4,
        decoder_channels: Tuple[int, ...] = (128, 128, 64, 32),
        activation=None,
        drop_path_rate: float = 0.0,
        use_neighbour_attn: bool = True,
        use_grid_attn: bool = True,
    ):
        super().__init__()

        if len(decoder_channels) != int(encoder_depth):
            raise ValueError(
                f"decoder_channels length must match encoder_depth, got {len(decoder_channels)} and {encoder_depth}"
            )

        self.encoder = RadarMaxVitEncoder(
            in_channels=in_channels,
            depth=encoder_depth,
            drop_path_rate=drop_path_rate,
            use_neighbour_attn=use_neighbour_attn,
            use_grid_attn=use_grid_attn,
        )
        self.decoder = UnetDecoder(
            encoder_channels=self.encoder.out_channels,
            decoder_channels=decoder_channels,
            n_blocks=encoder_depth,
        )
        self.segmentation_head = SegmentationHead(
            in_channels=decoder_channels[-1],
            out_channels=classes,
            activation=activation,
            kernel_size=3,
        )

        self.name = "radar-direct-unet"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        decoder_output = self.decoder(*features)
        masks = self.segmentation_head(decoder_output)

        return masks
