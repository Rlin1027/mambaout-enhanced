"""
Test suite for MambaOut architecture analysis module.

Tests cover:
- Parameter counting accuracy
- FLOPs estimation
- Receptive field computation
- Gate statistics analysis
- Conv ratio impact analysis
- Multi-model comparison
- Helper functions
- Edge cases
"""

import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pytest
import torch
import torch.nn as nn
from functools import partial

from models.mambaout import MambaOut, mambaout_femto, GatedCNNBlock, StemLayer, DownsampleLayer
from mambaout_enhanced.analysis import (
    ModelAnalyzer,
    GatingAnalyzer,
    ArchitectureComparator,
    count_conv_flops,
    count_linear_flops,
    get_feature_dimensions
)


# Fixtures

@pytest.fixture
def femto_model():
    """Create a femto model for testing."""
    model = mambaout_femto(pretrained=False, num_classes=1000)
    model.eval()
    return model


@pytest.fixture
def tiny_model():
    """Create a tiny model for testing."""
    model = MambaOut(
        depths=[3, 3, 9, 3],
        dims=[96, 192, 384, 576],
        num_classes=1000
    )
    model.eval()
    return model


@pytest.fixture
def custom_small_model():
    """Create a small custom model for edge case testing."""
    model = MambaOut(
        depths=[2, 2],
        dims=[64, 128],
        num_classes=10
    )
    model.eval()
    return model


@pytest.fixture
def sample_input():
    """Create sample input tensor."""
    return torch.randn(2, 3, 224, 224)


@pytest.fixture
def small_input():
    """Create smaller input tensor."""
    return torch.randn(1, 3, 112, 112)


# Helper Function Tests

class TestHelperFunctions:
    """Test helper functions for FLOPs calculation."""

    def test_count_conv_flops_basic(self):
        """Test basic convolution FLOPs counting."""
        conv = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        flops = count_conv_flops(conv, 224, 224)

        # Expected: 2 * 224 * 224 * 3 * 64 * 3 * 3 = 173,408,256
        assert flops == 2 * 224 * 224 * 3 * 64 * 3 * 3
        assert flops > 0

    def test_count_conv_flops_stride(self):
        """Test convolution FLOPs with stride."""
        conv = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        flops = count_conv_flops(conv, 224, 224)

        # Output size: (224 + 2 - 3) / 2 + 1 = 112
        # Expected: 2 * 112 * 112 * 64 * 128 * 3 * 3
        expected = 2 * 112 * 112 * 64 * 128 * 3 * 3
        assert flops == expected

    def test_count_conv_flops_depthwise(self):
        """Test depthwise convolution FLOPs."""
        conv = nn.Conv2d(64, 64, kernel_size=7, stride=1, padding=3, groups=64)
        flops = count_conv_flops(conv, 56, 56)

        # Depthwise: groups = in_channels
        # Expected: 2 * 56 * 56 * 64 * 64 * 7 * 7 / 64 = 2 * 56 * 56 * 64 * 7 * 7
        expected = 2 * 56 * 56 * 64 * 7 * 7
        assert flops == expected

    def test_count_linear_flops(self):
        """Test linear layer FLOPs counting."""
        linear = nn.Linear(512, 1000)
        flops = count_linear_flops(linear)

        # Expected: 2 * 512 * 1000 = 1,024,000
        assert flops == 2 * 512 * 1000
        assert flops > 0

    def test_count_linear_flops_large(self):
        """Test linear layer FLOPs with large dimensions."""
        linear = nn.Linear(2048, 4096)
        flops = count_linear_flops(linear)

        expected = 2 * 2048 * 4096
        assert flops == expected


# ModelAnalyzer Tests

class TestModelAnalyzer:
    """Test ModelAnalyzer class functionality."""

    def test_analyzer_initialization(self, femto_model):
        """Test analyzer initializes correctly."""
        analyzer = ModelAnalyzer(femto_model)
        assert analyzer.model == femto_model
        assert analyzer._feature_dims is None

    def test_count_parameters_femto(self, femto_model):
        """Test parameter counting for femto model."""
        analyzer = ModelAnalyzer(femto_model)
        params = analyzer.count_parameters(trainable_only=True)

        assert 'total' in params
        assert 'by_stage' in params
        assert 'by_type' in params

        # Femto should have reasonable parameter count
        assert params['total'] > 1_000_000  # At least 1M params
        assert params['total'] < 50_000_000  # Less than 50M params

        # Check stage breakdown exists
        assert 'stem' in params['by_stage']
        assert 'stage_0' in params['by_stage']
        assert 'head' in params['by_stage']

        # Check type breakdown
        assert 'conv' in params['by_type']
        assert 'linear' in params['by_type']

    def test_count_parameters_all_vs_trainable(self, femto_model):
        """Test trainable vs all parameters."""
        analyzer = ModelAnalyzer(femto_model)
        all_params = analyzer.count_parameters(trainable_only=False)
        trainable_params = analyzer.count_parameters(trainable_only=True)

        # All params should be >= trainable (usually equal unless some frozen)
        assert all_params['total'] >= trainable_params['total']

    def test_estimate_flops_femto(self, femto_model):
        """Test FLOPs estimation for femto model."""
        analyzer = ModelAnalyzer(femto_model)
        flops = analyzer.estimate_flops(input_size=(1, 3, 224, 224))

        assert 'total' in flops
        assert 'by_stage' in flops
        assert 'by_operation' in flops

        # FLOPs should be reasonable (billions range for vision models)
        assert flops['total'] > 100_000_000  # At least 100M FLOPs
        assert flops['total'] < 100_000_000_000  # Less than 100G FLOPs

        # Check operation breakdown
        assert 'conv' in flops['by_operation']
        assert 'linear' in flops['by_operation']

    def test_estimate_flops_different_input_size(self, femto_model):
        """Test FLOPs estimation with different input sizes."""
        analyzer = ModelAnalyzer(femto_model)
        flops_224 = analyzer.estimate_flops(input_size=(1, 3, 224, 224))
        flops_112 = analyzer.estimate_flops(input_size=(1, 3, 112, 112))

        # Smaller input should have fewer FLOPs
        assert flops_112['total'] < flops_224['total']

    def test_compute_receptive_field(self, femto_model):
        """Test receptive field computation."""
        analyzer = ModelAnalyzer(femto_model)
        rf = analyzer.compute_receptive_field()

        assert 'stem' in rf
        assert 'stage_0' in rf

        # Receptive field should grow through stages
        prev_rf = 0
        for key in sorted([k for k in rf.keys() if k.startswith('stage_')]):
            assert rf[key] > prev_rf
            prev_rf = rf[key]

        # Final receptive field should be substantial
        assert rf['stage_3'] > 100

    def test_get_model_summary(self, femto_model):
        """Test model summary generation."""
        analyzer = ModelAnalyzer(femto_model)
        summary = analyzer.get_model_summary()

        assert isinstance(summary, str)
        assert len(summary) > 100
        assert 'Total Parameters' in summary
        assert 'Total FLOPs' in summary
        assert 'Receptive Field' in summary

    def test_parameter_sum_consistency(self, femto_model):
        """Test that stage parameters sum to total."""
        analyzer = ModelAnalyzer(femto_model)
        params = analyzer.count_parameters()

        stage_sum = sum(params['by_stage'].values())
        assert stage_sum == params['total']

    def test_flops_sum_consistency(self, femto_model):
        """Test that stage FLOPs sum to total."""
        analyzer = ModelAnalyzer(femto_model)
        flops = analyzer.estimate_flops()

        stage_sum = sum(flops['by_stage'].values())
        assert stage_sum == flops['total']


# GatingAnalyzer Tests

class TestGatingAnalyzer:
    """Test GatingAnalyzer class functionality."""

    def test_analyzer_initialization(self, femto_model):
        """Test gating analyzer initializes correctly."""
        analyzer = GatingAnalyzer(femto_model)
        assert analyzer.model == femto_model
        assert analyzer.gate_activations == []
        assert analyzer.hooks == []

    def test_analyze_gate_statistics(self, femto_model, sample_input):
        """Test gate statistics analysis."""
        analyzer = GatingAnalyzer(femto_model)
        stats = analyzer.analyze_gate_statistics(sample_input)

        assert 'by_stage' in stats
        assert 'overall' in stats

        # Check stage statistics
        for i in range(femto_model.num_stage):
            stage_key = f'stage_{i}'
            assert stage_key in stats['by_stage']
            stage_stats = stats['by_stage'][stage_key]

            assert 'mean' in stage_stats
            assert 'std' in stage_stats
            assert 'sparsity' in stage_stats
            assert 'min' in stage_stats
            assert 'max' in stage_stats

            # Sparsity should be between 0 and 1
            assert 0 <= stage_stats['sparsity'] <= 1

    def test_analyze_gate_statistics_hooks_removed(self, femto_model, sample_input):
        """Test that hooks are properly removed after analysis."""
        analyzer = GatingAnalyzer(femto_model)
        analyzer.analyze_gate_statistics(sample_input)

        # Hooks should be cleared
        assert len(analyzer.hooks) == 0

    def test_analyze_conv_ratio_impact(self, femto_model, sample_input):
        """Test conv ratio impact analysis."""
        analyzer = GatingAnalyzer(femto_model)
        allocation = analyzer.analyze_conv_ratio_impact(sample_input)

        # Should have allocation for each stage
        for i in range(femto_model.num_stage):
            stage_key = f'stage_{i}'
            assert stage_key in allocation

            stage_blocks = allocation[stage_key]
            assert len(stage_blocks) > 0

            for block_info in stage_blocks:
                assert 'block' in block_info
                assert 'dim' in block_info
                assert 'hidden' in block_info
                assert 'identity_channels' in block_info
                assert 'conv_channels' in block_info
                assert 'conv_ratio' in block_info

                # Conv ratio should be positive
                assert block_info['conv_ratio'] >= 0

    def test_gate_statistics_different_inputs(self, femto_model):
        """Test gate statistics with different input sizes."""
        analyzer = GatingAnalyzer(femto_model)

        stats_large = analyzer.analyze_gate_statistics(torch.randn(1, 3, 224, 224))
        stats_small = analyzer.analyze_gate_statistics(torch.randn(1, 3, 112, 112))

        # Both should have valid statistics
        assert 'overall' in stats_large
        assert 'overall' in stats_small


# ArchitectureComparator Tests

class TestArchitectureComparator:
    """Test ArchitectureComparator class functionality."""

    def test_comparator_initialization(self):
        """Test comparator initializes empty."""
        comp = ArchitectureComparator()
        assert len(comp.models) == 0
        assert len(comp.analyzers) == 0

    def test_register_model(self, femto_model):
        """Test model registration."""
        comp = ArchitectureComparator()
        comp.register_model('femto', femto_model)

        assert 'femto' in comp.models
        assert 'femto' in comp.analyzers
        assert comp.models['femto'] == femto_model

    def test_compare_single_model(self, femto_model):
        """Test comparison with single model."""
        comp = ArchitectureComparator()
        comp.register_model('femto', femto_model)

        result = comp.compare()

        assert 'models' in result
        assert 'femto' in result['models']
        assert 'parameters' in result
        assert 'flops' in result
        assert 'architecture' in result

    def test_compare_multiple_models(self, femto_model, tiny_model):
        """Test comparison with multiple models."""
        comp = ArchitectureComparator()
        comp.register_model('femto', femto_model)
        comp.register_model('tiny', tiny_model)

        result = comp.compare()

        assert len(result['models']) == 2
        assert 'femto' in result['parameters']
        assert 'tiny' in result['parameters']

        # Tiny should have more parameters than femto
        femto_params = result['parameters']['femto']['total']
        tiny_params = result['parameters']['tiny']['total']
        assert tiny_params > femto_params

    def test_generate_report_empty(self):
        """Test report generation with no models."""
        comp = ArchitectureComparator()
        report = comp.generate_report()

        assert isinstance(report, str)
        assert 'No models' in report

    def test_generate_report_with_models(self, femto_model, tiny_model):
        """Test report generation with models."""
        comp = ArchitectureComparator()
        comp.register_model('femto', femto_model)
        comp.register_model('tiny', tiny_model)

        report = comp.generate_report()

        assert isinstance(report, str)
        assert 'femto' in report
        assert 'tiny' in report
        assert 'Parameters' in report
        assert 'FLOPs' in report


# Feature Dimension Tests

class TestFeatureDimensions:
    """Test feature dimension tracking."""

    def test_get_feature_dimensions(self, femto_model):
        """Test feature dimension tracking through stages."""
        dims = get_feature_dimensions(femto_model, input_size=(1, 3, 224, 224))

        # Should have dimensions for each stage
        assert len(dims) == femto_model.num_stage

        # Check dimension structure
        for stage_dim in dims:
            assert 'stage' in stage_dim
            assert 'h' in stage_dim
            assert 'w' in stage_dim
            assert 'c' in stage_dim

        # Spatial dimensions should decrease through stages
        prev_h = 224
        for stage_dim in dims:
            assert stage_dim['h'] <= prev_h
            prev_h = stage_dim['h']

    def test_get_feature_dimensions_small_input(self, femto_model):
        """Test feature dimensions with smaller input."""
        dims = get_feature_dimensions(femto_model, input_size=(1, 3, 112, 112))

        # Should still have dimensions for each stage
        assert len(dims) == femto_model.num_stage

        # First stage should have smaller spatial dimensions
        assert dims[0]['h'] < 56


# Edge Case Tests

class TestEdgeCases:
    """Test edge cases and special scenarios."""

    def test_small_model_analysis(self, custom_small_model):
        """Test analysis on smaller custom model."""
        analyzer = ModelAnalyzer(custom_small_model)

        params = analyzer.count_parameters()
        flops = analyzer.estimate_flops()
        rf = analyzer.compute_receptive_field()

        assert params['total'] > 0
        assert flops['total'] > 0
        assert len(rf) > 0

    def test_single_batch_input(self, femto_model):
        """Test with single-item batch."""
        analyzer = GatingAnalyzer(femto_model)
        single_input = torch.randn(1, 3, 224, 224)

        stats = analyzer.analyze_gate_statistics(single_input)
        assert 'overall' in stats

    def test_parameter_breakdown_completeness(self, femto_model):
        """Test that all parameter types are accounted for."""
        analyzer = ModelAnalyzer(femto_model)
        params = analyzer.count_parameters()

        # Sum of by_type should approximately equal total
        # (might have small discrepancies due to categorization)
        type_sum = sum(params['by_type'].values())
        # Allow small tolerance for uncategorized params
        assert abs(type_sum - params['total']) < params['total'] * 0.01

    def test_receptive_field_monotonic_growth(self, tiny_model):
        """Test that receptive field grows monotonically."""
        analyzer = ModelAnalyzer(tiny_model)
        rf = analyzer.compute_receptive_field()

        # Extract stage receptive fields in order
        stage_rfs = [rf[f'stage_{i}'] for i in range(tiny_model.num_stage)]

        # Should be monotonically increasing
        for i in range(len(stage_rfs) - 1):
            assert stage_rfs[i + 1] > stage_rfs[i]

    def test_analyzer_with_inference_mode(self, femto_model):
        """Test analyzer works in inference mode."""
        with torch.inference_mode():
            analyzer = ModelAnalyzer(femto_model)
            params = analyzer.count_parameters()

            assert params['total'] > 0

    def test_gating_analyzer_no_grad(self, femto_model, sample_input):
        """Test gating analyzer doesn't compute gradients."""
        analyzer = GatingAnalyzer(femto_model)

        with torch.no_grad():
            stats = analyzer.analyze_gate_statistics(sample_input)

        assert 'overall' in stats
        # Verify no gradients were computed
        for activation in analyzer.gate_activations:
            assert not activation.requires_grad
