"""
Architecture Analysis Module for MambaOut

Provides comprehensive analysis tools for MambaOut model architecture including:
- Parameter counting with per-stage breakdown
- FLOPs estimation
- Receptive field computation
- Gating mechanism analysis
- Multi-model comparison
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


def count_conv_flops(module: nn.Conv2d, input_h: int, input_w: int) -> int:
    """
    Calculate FLOPs for a Conv2d layer.

    FLOPs = 2 * output_h * output_w * in_channels * out_channels * kernel_h * kernel_w / groups

    Args:
        module: Conv2d module
        input_h: Input height
        input_w: Input width

    Returns:
        Total FLOPs for this convolution
    """
    kernel_h, kernel_w = module.kernel_size if isinstance(module.kernel_size, tuple) else (module.kernel_size, module.kernel_size)
    stride_h, stride_w = module.stride if isinstance(module.stride, tuple) else (module.stride, module.stride)
    padding_h, padding_w = module.padding if isinstance(module.padding, tuple) else (module.padding, module.padding)

    output_h = (input_h + 2 * padding_h - kernel_h) // stride_h + 1
    output_w = (input_w + 2 * padding_w - kernel_w) // stride_w + 1

    in_channels = module.in_channels
    out_channels = module.out_channels
    groups = module.groups

    # FLOPs = multiply-adds * 2 (for both multiply and add)
    flops = 2 * output_h * output_w * in_channels * out_channels * kernel_h * kernel_w / groups

    return int(flops)


def count_linear_flops(module: nn.Linear) -> int:
    """
    Calculate FLOPs for a Linear layer.

    FLOPs = 2 * in_features * out_features

    Args:
        module: Linear module

    Returns:
        Total FLOPs for this linear layer
    """
    return 2 * module.in_features * module.out_features


def get_feature_dimensions(model: nn.Module, input_size: Tuple[int, int, int, int] = (1, 3, 224, 224)) -> List[Dict[str, any]]:
    """
    Track spatial dimensions through each stage of the model.

    Args:
        model: MambaOut model
        input_size: Input tensor size (B, C, H, W)

    Returns:
        List of dicts with stage info: {'stage': int, 'h': int, 'w': int, 'c': int}
    """
    dimensions = []

    with torch.no_grad():
        x = torch.randn(input_size)

        # Track through each stage
        for i in range(model.num_stage):
            x = model.downsample_layers[i](x)

            # Handle different data formats
            if len(x.shape) == 4:  # (B, C, H, W)
                b, c, h, w = x.shape
            else:  # (B, H, W, C)
                b, h, w, c = x.shape

            dimensions.append({
                'stage': i,
                'h': h,
                'w': w,
                'c': c
            })

            x = model.stages[i](x)

    return dimensions


class ModelAnalyzer:
    """Comprehensive model architecture analyzer."""

    def __init__(self, model: nn.Module):
        """
        Initialize analyzer with a MambaOut model.

        Args:
            model: MambaOut model instance
        """
        self.model = model
        self._feature_dims = None

    def count_parameters(self, trainable_only: bool = True) -> Dict:
        """
        Count model parameters with detailed breakdown.

        Args:
            trainable_only: If True, count only trainable parameters

        Returns:
            Dict with 'total', 'by_stage', and 'by_type' breakdowns
        """
        by_stage = {}
        by_type = defaultdict(int)

        # Count stem parameters
        stem_params = 0
        for name, param in self.model.downsample_layers[0].named_parameters():
            if not trainable_only or param.requires_grad:
                stem_params += param.numel()
                if 'conv' in name or isinstance(param, nn.Conv2d):
                    by_type['conv'] += param.numel()
                elif 'norm' in name:
                    by_type['norm'] += param.numel()
        by_stage['stem'] = stem_params

        # Count each stage
        for i in range(self.model.num_stage):
            stage_params = 0

            # Downsample layer (skip stem which is index 0)
            if i > 0:
                for name, param in self.model.downsample_layers[i].named_parameters():
                    if not trainable_only or param.requires_grad:
                        stage_params += param.numel()
                        if 'conv' in name:
                            by_type['conv'] += param.numel()
                        elif 'norm' in name:
                            by_type['norm'] += param.numel()

            # Stage blocks
            for name, param in self.model.stages[i].named_parameters():
                if not trainable_only or param.requires_grad:
                    stage_params += param.numel()
                    if 'conv' in name:
                        by_type['conv'] += param.numel()
                    elif 'fc' in name or 'linear' in name.lower():
                        by_type['linear'] += param.numel()
                    elif 'norm' in name:
                        by_type['norm'] += param.numel()

            by_stage[f'stage_{i}'] = stage_params

        # Count head parameters
        head_params = 0
        for name, param in self.model.head.named_parameters():
            if not trainable_only or param.requires_grad:
                head_params += param.numel()
                if 'fc' in name or 'linear' in name.lower():
                    by_type['linear'] += param.numel()
                elif 'norm' in name:
                    by_type['norm'] += param.numel()
        by_stage['head'] = head_params

        # Count output norm
        norm_params = 0
        for param in self.model.norm.parameters():
            if not trainable_only or param.requires_grad:
                norm_params += param.numel()
                by_type['norm'] += param.numel()
        by_stage['output_norm'] = norm_params

        total = sum(by_stage.values())

        return {
            'total': total,
            'by_stage': by_stage,
            'by_type': dict(by_type)
        }

    def estimate_flops(self, input_size: Tuple[int, int, int, int] = (1, 3, 224, 224)) -> Dict:
        """
        Estimate FLOPs by tracing model execution.

        Args:
            input_size: Input tensor size (B, C, H, W)

        Returns:
            Dict with 'total', 'by_stage', and 'by_operation' breakdowns
        """
        by_stage = {}
        by_operation = defaultdict(int)

        b, c, h, w = input_size

        # Stem FLOPs
        stem = self.model.downsample_layers[0]
        stem_flops = 0

        # First conv in stem
        conv1_flops = count_conv_flops(stem.conv1, h, w)
        stem_flops += conv1_flops
        by_operation['conv'] += conv1_flops

        # Update dimensions after first conv
        h = (h + 2 * 1 - 3) // 2 + 1
        w = (w + 2 * 1 - 3) // 2 + 1

        # Second conv in stem
        conv2_flops = count_conv_flops(stem.conv2, h, w)
        stem_flops += conv2_flops
        by_operation['conv'] += conv2_flops

        # Update dimensions after second conv
        h = (h + 2 * 1 - 3) // 2 + 1
        w = (w + 2 * 1 - 3) // 2 + 1

        by_stage['stem'] = stem_flops

        # Process each stage
        for i in range(self.model.num_stage):
            stage_flops = 0

            # Downsample layer (skip stem)
            if i > 0:
                downsample = self.model.downsample_layers[i]
                down_flops = count_conv_flops(downsample.conv, h, w)
                stage_flops += down_flops
                by_operation['conv'] += down_flops

                # Update dimensions after downsample
                h = (h + 2 * 1 - 3) // 2 + 1
                w = (w + 2 * 1 - 3) // 2 + 1

            # GatedCNN blocks in this stage
            stage = self.model.stages[i]
            for block in stage:
                # fc1: Linear projection
                fc1_flops = count_linear_flops(block.fc1) * h * w
                stage_flops += fc1_flops
                by_operation['linear'] += fc1_flops

                # Depthwise conv
                conv_flops = count_conv_flops(block.conv, h, w)
                stage_flops += conv_flops
                by_operation['conv'] += conv_flops

                # fc2: Linear projection
                fc2_flops = count_linear_flops(block.fc2) * h * w
                stage_flops += fc2_flops
                by_operation['linear'] += fc2_flops

                # Gating activation (approximate)
                gate_flops = h * w * block.fc1.out_features // 2
                stage_flops += gate_flops
                by_operation['activation'] += gate_flops

            by_stage[f'stage_{i}'] = stage_flops

        # Head FLOPs (global average pooling is negligible)
        head_flops = 0
        if hasattr(self.model.head, 'fc1'):
            head_flops += count_linear_flops(self.model.head.fc1)
            head_flops += count_linear_flops(self.model.head.fc2)
        else:
            # Simple linear head
            for module in self.model.head.modules():
                if isinstance(module, nn.Linear):
                    head_flops += count_linear_flops(module)

        by_stage['head'] = head_flops
        by_operation['linear'] += head_flops

        total = sum(by_stage.values())

        return {
            'total': total,
            'by_stage': by_stage,
            'by_operation': dict(by_operation)
        }

    def compute_receptive_field(self) -> Dict:
        """
        Calculate theoretical receptive field at each stage.

        Returns:
            Dict with per-stage receptive field sizes
        """
        rf_by_stage = {}

        # Start with receptive field of 1
        rf = 1
        stride_product = 1

        # Stem: two conv layers with k=3, s=2, p=1
        for _ in range(2):
            rf = rf + (3 - 1) * stride_product
            stride_product *= 2

        rf_by_stage['stem'] = rf

        # Process each stage
        for i in range(self.model.num_stage):
            # Downsample (skip for first stage, already handled in stem)
            if i > 0:
                rf = rf + (3 - 1) * stride_product
                stride_product *= 2

            # Each GatedCNN block
            stage = self.model.stages[i]
            for block in stage:
                kernel_size = block.conv.kernel_size[0] if isinstance(block.conv.kernel_size, tuple) else block.conv.kernel_size
                # Depthwise conv with stride=1
                rf = rf + (kernel_size - 1) * stride_product

            rf_by_stage[f'stage_{i}'] = rf

        return rf_by_stage

    def get_model_summary(self) -> str:
        """
        Generate human-readable model summary.

        Returns:
            Formatted summary string
        """
        params = self.count_parameters()
        flops = self.estimate_flops()
        rf = self.compute_receptive_field()

        summary = []
        summary.append("=" * 60)
        summary.append("MambaOut Model Summary")
        summary.append("=" * 60)
        summary.append(f"Total Parameters: {params['total']:,}")
        summary.append(f"Total FLOPs: {flops['total']:,} ({flops['total']/1e9:.2f}G)")
        summary.append("")

        summary.append("Parameters by Stage:")
        for stage, count in params['by_stage'].items():
            percentage = 100 * count / params['total']
            summary.append(f"  {stage:12s}: {count:12,} ({percentage:5.2f}%)")
        summary.append("")

        summary.append("Parameters by Type:")
        for ptype, count in params['by_type'].items():
            percentage = 100 * count / params['total']
            summary.append(f"  {ptype:12s}: {count:12,} ({percentage:5.2f}%)")
        summary.append("")

        summary.append("FLOPs by Stage:")
        for stage, count in flops['by_stage'].items():
            percentage = 100 * count / flops['total']
            summary.append(f"  {stage:12s}: {count:12,} ({percentage:5.2f}%)")
        summary.append("")

        summary.append("Receptive Field by Stage:")
        for stage, size in rf.items():
            summary.append(f"  {stage:12s}: {size:4d}x{size:4d}")
        summary.append("=" * 60)

        return "\n".join(summary)


class GatingAnalyzer:
    """Analyzer for gating mechanism in GatedCNN blocks."""

    def __init__(self, model: nn.Module):
        """
        Initialize gating analyzer.

        Args:
            model: MambaOut model instance
        """
        self.model = model
        self.gate_activations = []
        self.hooks = []

    def analyze_gate_statistics(self, input_tensor: torch.Tensor) -> Dict:
        """
        Analyze gate activation statistics during forward pass.

        Args:
            input_tensor: Input tensor to pass through model

        Returns:
            Dict with mean, std, sparsity per stage
        """
        self.gate_activations = []
        self.hooks = []

        # Register hooks on all GatedCNN blocks
        block_counts = [0] * self.model.num_stage
        for stage_idx in range(self.model.num_stage):
            for block in self.model.stages[stage_idx]:
                # Create closure to capture block reference
                def make_hook(blk):
                    def hook(module, input, output):
                        # output is after fc1, before split
                        # Extract just the gate portion (first split_indices[0] channels)
                        gate_size = blk.split_indices[0]
                        gate = output[..., :gate_size]
                        self.gate_activations.append(gate.detach().cpu())
                    return hook

                handle = block.fc1.register_forward_hook(make_hook(block))
                self.hooks.append(handle)
                block_counts[stage_idx] += 1

        # Forward pass
        with torch.no_grad():
            _ = self.model(input_tensor)

        # Remove hooks
        for handle in self.hooks:
            handle.remove()
        self.hooks = []

        # Analyze collected activations
        stats_by_stage = {}
        idx = 0

        for stage_idx in range(self.model.num_stage):
            stage_gates = []
            for _ in range(block_counts[stage_idx]):
                if idx < len(self.gate_activations):
                    stage_gates.append(self.gate_activations[idx])
                    idx += 1

            if stage_gates:
                # Concatenate all blocks in this stage
                all_gates = torch.cat([g.flatten() for g in stage_gates])

                stats_by_stage[f'stage_{stage_idx}'] = {
                    'mean': float(all_gates.mean()),
                    'std': float(all_gates.std()),
                    'sparsity': float((all_gates.abs() < 0.01).float().mean()),
                    'min': float(all_gates.min()),
                    'max': float(all_gates.max())
                }

        # Overall statistics
        if self.gate_activations:
            all_gates = torch.cat([g.flatten() for g in self.gate_activations])
            overall = {
                'mean': float(all_gates.mean()),
                'std': float(all_gates.std()),
                'sparsity': float((all_gates.abs() < 0.01).float().mean()),
                'min': float(all_gates.min()),
                'max': float(all_gates.max())
            }
        else:
            overall = {}

        return {
            'by_stage': stats_by_stage,
            'overall': overall
        }

    def analyze_conv_ratio_impact(self, input_tensor: torch.Tensor) -> Dict:
        """
        Analyze channel allocation between identity and conv paths.

        Args:
            input_tensor: Input tensor to pass through model

        Returns:
            Dict with per-block channel allocation
        """
        allocation = {}

        for stage_idx in range(self.model.num_stage):
            stage_blocks = []
            for block_idx, block in enumerate(self.model.stages[stage_idx]):
                # split_indices = (hidden, hidden - conv_channels, conv_channels)
                # where hidden = expansion_ratio * dim
                hidden, identity_channels, conv_channels = block.split_indices

                dim = block.norm.normalized_shape[0]

                stage_blocks.append({
                    'block': block_idx,
                    'dim': dim,
                    'hidden': hidden,
                    'identity_channels': identity_channels,
                    'conv_channels': conv_channels,
                    'conv_ratio': conv_channels / dim if dim > 0 else 0
                })

            allocation[f'stage_{stage_idx}'] = stage_blocks

        return allocation


class ArchitectureComparator:
    """Compare multiple MambaOut model architectures."""

    def __init__(self):
        """Initialize empty model registry."""
        self.models = {}
        self.analyzers = {}

    def register_model(self, name: str, model: nn.Module):
        """
        Register a model for comparison.

        Args:
            name: Model name
            model: MambaOut model instance
        """
        self.models[name] = model
        self.analyzers[name] = ModelAnalyzer(model)

    def compare(self) -> Dict:
        """
        Compare all registered models.

        Returns:
            Structured comparison dict
        """
        if not self.models:
            return {}

        comparison = {
            'models': list(self.models.keys()),
            'parameters': {},
            'flops': {},
            'architecture': {},
            'receptive_fields': {}
        }

        for name, analyzer in self.analyzers.items():
            model = self.models[name]
            params = analyzer.count_parameters()
            flops = analyzer.estimate_flops()
            rf = analyzer.compute_receptive_field()

            comparison['parameters'][name] = {
                'total': params['total'],
                'by_stage': params['by_stage']
            }

            comparison['flops'][name] = {
                'total': flops['total'],
                'by_stage': flops['by_stage']
            }

            # Architecture details
            if hasattr(model, 'num_stage'):
                depths = []
                dims = []
                for i in range(model.num_stage):
                    depths.append(len(model.stages[i]))
                    # Get dimension from first block in stage
                    if len(model.stages[i]) > 0:
                        block = model.stages[i][0]
                        dims.append(block.norm.normalized_shape[0])

                comparison['architecture'][name] = {
                    'depths': depths,
                    'dims': dims,
                    'num_stages': model.num_stage
                }

            comparison['receptive_fields'][name] = rf

        return comparison

    def generate_report(self) -> str:
        """
        Generate formatted comparison table.

        Returns:
            Formatted comparison string
        """
        comp = self.compare()

        if not comp or not comp.get('models'):
            return "No models registered for comparison."

        report = []
        report.append("=" * 80)
        report.append("MambaOut Model Comparison")
        report.append("=" * 80)
        report.append("")

        # Parameters comparison
        report.append("Total Parameters:")
        for model_name in comp['models']:
            params = comp['parameters'][model_name]['total']
            report.append(f"  {model_name:20s}: {params:12,}")
        report.append("")

        # FLOPs comparison
        report.append("Total FLOPs:")
        for model_name in comp['models']:
            flops = comp['flops'][model_name]['total']
            report.append(f"  {model_name:20s}: {flops:12,} ({flops/1e9:6.2f}G)")
        report.append("")

        # Architecture comparison
        report.append("Architecture (depths, dims):")
        for model_name in comp['models']:
            if model_name in comp['architecture']:
                arch = comp['architecture'][model_name]
                depths_str = str(arch['depths'])
                dims_str = str(arch['dims'])
                report.append(f"  {model_name:20s}: depths={depths_str}, dims={dims_str}")
        report.append("")

        # Receptive field comparison (final stage)
        report.append("Final Receptive Field:")
        for model_name in comp['models']:
            rf = comp['receptive_fields'][model_name]
            # Get last stage RF
            last_stage = max([k for k in rf.keys() if k.startswith('stage_')])
            rf_size = rf[last_stage]
            report.append(f"  {model_name:20s}: {rf_size}x{rf_size}")
        report.append("")

        report.append("=" * 80)

        return "\n".join(report)
