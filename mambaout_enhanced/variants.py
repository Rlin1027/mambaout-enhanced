"""
MambaOut Model Variants and Architecture Tools

This module provides:
- Hybrid attention-gated blocks
- Multi-scale gated blocks
- Flexible model builder with mixed block types
- Preset configurations for different model sizes
- Knowledge distillation wrapper
"""

import sys
import os
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict, Any, Type

from models.mambaout import (
    GatedCNNBlock,
    StemLayer,
    DownsampleLayer,
    MlpHead,
    MambaOut,
    DOWNSAMPLE_LAYERS_FOUR_STAGES
)


class AttentionGatedBlock(nn.Module):
    """
    Hybrid block combining lightweight self-attention with gated convolution.
    Splits channels: attn_ratio fraction goes through attention, rest through gated CNN.
    """
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        expansion_ratio: float = 8/3,
        kernel_size: int = 7,
        conv_ratio: float = 1.0,
        attn_ratio: float = 0.5,
        drop_path: float = 0.,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
        act_layer: Type[nn.Module] = nn.GELU
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.attn_ratio = attn_ratio

        # Split channels between attention and conv paths
        self.attn_dim = int(dim * attn_ratio)
        self.conv_dim = dim - self.attn_dim

        # Ensure attention dim is divisible by num_heads
        self.attn_dim = (self.attn_dim // num_heads) * num_heads
        self.conv_dim = dim - self.attn_dim

        self.head_dim = self.attn_dim // num_heads if self.attn_dim > 0 else 0

        self.norm = norm_layer(dim)

        # Attention path (if attn_dim > 0)
        if self.attn_dim > 0:
            self.qkv = nn.Linear(self.attn_dim, self.attn_dim * 3)
            self.attn_proj = nn.Linear(self.attn_dim, self.attn_dim)

        # Gated CNN path (if conv_dim > 0)
        if self.conv_dim > 0:
            hidden = int(self.conv_dim * expansion_ratio)
            self.fc1 = nn.Linear(self.conv_dim, hidden * 2)
            self.act = act_layer()

            conv_channels = int(self.conv_dim * conv_ratio)
            self.split_indices = (hidden, hidden - conv_channels, conv_channels)
            padding = kernel_size // 2
            self.conv = nn.Conv2d(
                conv_channels, conv_channels,
                kernel_size=kernel_size,
                padding=padding,
                groups=conv_channels
            )
            self.fc2 = nn.Linear(hidden, self.conv_dim)

        # Output projection
        self.output_proj = nn.Linear(dim, dim)

        # Drop path
        from timm.models.layers import DropPath
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        B, H, W, C = x.shape
        shortcut = x
        x = self.norm(x)

        outputs = []

        # Attention path
        if self.attn_dim > 0:
            x_attn = x[..., :self.attn_dim]
            # Flatten spatial dimensions for attention
            x_attn_flat = x_attn.reshape(B, H * W, self.attn_dim)

            # Q, K, V projections
            qkv = self.qkv(x_attn_flat).reshape(B, H * W, 3, self.num_heads, self.head_dim)
            qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, num_heads, H*W, head_dim)
            q, k, v = qkv[0], qkv[1], qkv[2]

            # Scaled dot-product attention
            scale = self.head_dim ** -0.5
            attn = (q @ k.transpose(-2, -1)) * scale
            attn = F.softmax(attn, dim=-1)

            # Apply attention to values
            x_attn = (attn @ v).transpose(1, 2).reshape(B, H * W, self.attn_dim)
            x_attn = self.attn_proj(x_attn)

            # Reshape back to spatial
            x_attn = x_attn.reshape(B, H, W, self.attn_dim)
            outputs.append(x_attn)

        # Gated CNN path
        if self.conv_dim > 0:
            x_conv = x[..., self.attn_dim:]

            # Gating mechanism following original GatedCNNBlock
            x_conv = self.fc1(x_conv)
            g, i, c = torch.split(x_conv, self.split_indices, dim=-1)

            # Depthwise conv
            c = c.permute(0, 3, 1, 2)  # BHWC -> BCHW
            c = self.conv(c)
            c = c.permute(0, 2, 3, 1)  # BCHW -> BHWC

            # Gate: act(g) * cat(i, c)
            x_conv = self.fc2(self.act(g) * torch.cat([i, c], dim=-1))
            outputs.append(x_conv)

        # Concatenate paths and project
        x = torch.cat(outputs, dim=-1)
        x = self.output_proj(x)

        return shortcut + self.drop_path(x)


class MultiScaleGatedBlock(nn.Module):
    """
    GatedCNNBlock variant using multiple kernel sizes simultaneously.
    Splits conv channels evenly across kernel sizes, runs parallel depthwise convs.
    """
    def __init__(
        self,
        dim: int,
        kernel_sizes: List[int] = [3, 5, 7],
        expansion_ratio: float = 8/3,
        conv_ratio: float = 1.0,
        drop_path: float = 0.,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
        act_layer: Type[nn.Module] = nn.GELU
    ):
        super().__init__()
        self.dim = dim
        self.kernel_sizes = kernel_sizes

        self.norm = norm_layer(dim)
        hidden = int(dim * expansion_ratio)

        # Expand to hidden*2 for gating
        self.fc1 = nn.Linear(dim, hidden * 2)
        self.act = act_layer()

        # Multi-scale convolutions - ensure divisible by number of scales
        conv_channels = int(dim * conv_ratio)
        self.conv_dim_per_scale = conv_channels // len(kernel_sizes)
        # Adjust conv_channels to be perfectly divisible
        conv_channels = self.conv_dim_per_scale * len(kernel_sizes)
        self.split_indices = (hidden, hidden - conv_channels, conv_channels)

        self.convs = nn.ModuleList([
            nn.Conv2d(
                self.conv_dim_per_scale,
                self.conv_dim_per_scale,
                kernel_size=k,
                padding=k // 2,
                groups=self.conv_dim_per_scale
            )
            for k in kernel_sizes
        ])

        # Project back to dim
        self.fc2 = nn.Linear(hidden, dim)

        # Drop path
        from timm.models.layers import DropPath
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        B, H, W, C = x.shape
        shortcut = x

        x = self.norm(x)
        x = self.fc1(x)

        # Split following original GatedCNNBlock pattern
        g, i, c = torch.split(x, self.split_indices, dim=-1)

        # Multi-scale convolutions on c
        c = c.permute(0, 3, 1, 2)  # BHWC -> BCHW

        # Split across scales and apply convs
        c_outputs = []
        for idx, conv in enumerate(self.convs):
            start = idx * self.conv_dim_per_scale
            end = (idx + 1) * self.conv_dim_per_scale
            c_out = conv(c[:, start:end])
            c_outputs.append(c_out)

        c = torch.cat(c_outputs, dim=1)
        c = c.permute(0, 2, 3, 1)  # BCHW -> BHWC

        # Gate: act(g) * cat(i, c)
        x = self.fc2(self.act(g) * torch.cat([i, c], dim=-1))

        return shortcut + self.drop_path(x)


class MambaOutVariant(nn.Module):
    """
    Flexible MambaOut model builder supporting different block types per stage.
    """
    def __init__(
        self,
        in_chans: int = 3,
        num_classes: int = 1000,
        depths: List[int] = [3, 3, 9, 3],
        dims: List[int] = [96, 192, 384, 576],
        block_types: Optional[List[Type[nn.Module]]] = None,
        block_kwargs: Optional[List[Dict[str, Any]]] = None,
        drop_path_rate: float = 0.,
        head_fn: Type[nn.Module] = MlpHead,
        head_dropout: float = 0.
    ):
        super().__init__()
        self.num_classes = num_classes

        # Default to GatedCNNBlock for all stages
        if block_types is None:
            block_types = [GatedCNNBlock] * len(depths)
        if block_kwargs is None:
            block_kwargs = [{}] * len(depths)

        # Stem
        self.stem = StemLayer(in_chans, dims[0])

        # Stochastic depth
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # Build stages
        self.stages = nn.ModuleList()
        cur = 0

        for i in range(len(depths)):
            # Downsample layer (except first stage)
            if i > 0:
                downsample = DownsampleLayer(dims[i-1], dims[i])
            else:
                downsample = nn.Identity()

            # Build blocks for this stage
            blocks = []
            for j in range(depths[i]):
                block_cls = block_types[i]
                kwargs = {
                    'dim': dims[i],
                    'drop_path': dp_rates[cur + j],
                    **block_kwargs[i]
                }
                blocks.append(block_cls(**kwargs))

            stage = nn.Sequential(downsample, *blocks)
            self.stages.append(stage)
            cur += depths[i]

        # Norm before head
        from functools import partial
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.norm = norm_layer(dims[-1])

        # Head
        self.head = head_fn(dims[-1], num_classes, head_dropout=head_dropout)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        # Global average pooling: (B, H, W, C) -> (B, C)
        return self.norm(x.mean([1, 2]))

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x


class ModelConfigBuilder:
    """
    Builder pattern for creating MambaOutVariant models with flexible configurations.
    """
    def __init__(self):
        self.config = {
            'depths': [3, 3, 9, 3],
            'dims': [96, 192, 384, 576],
            'block_types': None,
            'block_kwargs': None,
            'drop_path_rate': 0.,
            'head_dropout': 0.
        }

    def set_depths(self, depths: List[int]) -> 'ModelConfigBuilder':
        self.config['depths'] = depths
        return self

    def set_dims(self, dims: List[int]) -> 'ModelConfigBuilder':
        self.config['dims'] = dims
        return self

    def set_block_type(self, stage_idx: int, block_class: Type[nn.Module], **kwargs) -> 'ModelConfigBuilder':
        if self.config['block_types'] is None:
            num_stages = len(self.config['depths'])
            self.config['block_types'] = [GatedCNNBlock] * num_stages
            self.config['block_kwargs'] = [{}] * num_stages

        self.config['block_types'][stage_idx] = block_class
        self.config['block_kwargs'][stage_idx] = kwargs
        return self

    def set_kernel_sizes(self, sizes: List[int]) -> 'ModelConfigBuilder':
        """Set kernel sizes for MultiScaleGatedBlock across all stages."""
        num_stages = len(self.config['depths'])
        if self.config['block_kwargs'] is None:
            self.config['block_kwargs'] = [{}] * num_stages
        for i in range(num_stages):
            self.config['block_kwargs'][i]['kernel_sizes'] = sizes
        return self

    def set_drop_path_rate(self, rate: float) -> 'ModelConfigBuilder':
        self.config['drop_path_rate'] = rate
        return self

    def build(self, num_classes: int = 1000) -> MambaOutVariant:
        """Create model from configuration."""
        return MambaOutVariant(
            num_classes=num_classes,
            **self.config
        )

    @classmethod
    def from_preset(cls, name: str) -> 'ModelConfigBuilder':
        """Load a preset configuration."""
        presets = {
            'micro': {
                'depths': [2, 2, 6, 2],
                'dims': [32, 64, 128, 192]
            },
            'large': {
                'depths': [3, 5, 36, 3],
                'dims': [160, 320, 640, 960]
            },
            'hybrid_tiny': {
                'depths': [3, 3, 9, 3],
                'dims': [96, 192, 384, 576],
                'block_types': [GatedCNNBlock, GatedCNNBlock, AttentionGatedBlock, AttentionGatedBlock],
                'block_kwargs': [{}, {}, {}, {}]
            },
            'multiscale_tiny': {
                'depths': [3, 3, 9, 3],
                'dims': [96, 192, 384, 576],
                'block_types': [MultiScaleGatedBlock] * 4,
                'block_kwargs': [{'kernel_sizes': [3, 5, 7]}] * 4
            }
        }

        if name not in presets:
            raise ValueError(f"Unknown preset: {name}. Available: {list(presets.keys())}")

        builder = cls()
        preset = presets[name]
        for key, value in preset.items():
            builder.config[key] = value

        return builder


def mambaout_micro(**kwargs):
    """MambaOut-Micro: depths=[2,2,6,2], dims=[32,64,128,192]"""
    model = ModelConfigBuilder.from_preset('micro').build(**kwargs)
    return model


def mambaout_large(**kwargs):
    """MambaOut-Large: depths=[3,5,36,3], dims=[160,320,640,960]"""
    model = ModelConfigBuilder.from_preset('large').build(**kwargs)
    return model


def mambaout_hybrid_tiny(**kwargs):
    """MambaOut-Hybrid-Tiny: Tiny dims, last 2 stages use AttentionGatedBlock"""
    model = ModelConfigBuilder.from_preset('hybrid_tiny').build(**kwargs)
    return model


def mambaout_multiscale_tiny(**kwargs):
    """MambaOut-MultiScale-Tiny: Tiny dims with MultiScaleGatedBlock"""
    model = ModelConfigBuilder.from_preset('multiscale_tiny').build(**kwargs)
    return model


class DistillationWrapper(nn.Module):
    """
    Knowledge distillation wrapper for MambaOut models.
    Combines task loss (CE) with distillation loss (KL divergence).
    """
    def __init__(
        self,
        student: nn.Module,
        teacher: nn.Module,
        temperature: float = 4.0,
        alpha: float = 0.5
    ):
        super().__init__()
        self.student = student
        self.teacher = teacher
        self.temperature = temperature
        self.alpha = alpha

        # Freeze teacher
        for param in self.teacher.parameters():
            param.requires_grad = False
        self.teacher.eval()

    def forward(self, x, labels=None):
        """
        Returns dict with:
        - logits: student logits
        - distill_loss: KL divergence with teacher
        - task_loss: CE with labels (if provided)
        - total_loss: weighted combination
        """
        # Student forward
        student_logits = self.student(x)

        # Teacher forward (no gradients)
        with torch.no_grad():
            teacher_logits = self.teacher(x)

        # Distillation loss (KL divergence)
        T = self.temperature
        student_soft = F.log_softmax(student_logits / T, dim=-1)
        teacher_soft = F.softmax(teacher_logits / T, dim=-1)
        distill_loss = F.kl_div(student_soft, teacher_soft, reduction='batchmean') * (T * T)

        # Task loss (if labels provided)
        task_loss = None
        if labels is not None:
            task_loss = F.cross_entropy(student_logits, labels)

        # Total loss
        if task_loss is not None:
            total_loss = self.alpha * task_loss + (1 - self.alpha) * distill_loss
        else:
            total_loss = distill_loss

        return {
            'logits': student_logits,
            'distill_loss': distill_loss,
            'task_loss': task_loss,
            'total_loss': total_loss
        }
