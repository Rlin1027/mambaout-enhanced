"""
Tests for mambaout_enhanced.variants module
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pytest
import torch
import torch.nn as nn

from mambaout_enhanced.variants import (
    AttentionGatedBlock,
    MultiScaleGatedBlock,
    MambaOutVariant,
    ModelConfigBuilder,
    mambaout_micro,
    mambaout_large,
    mambaout_hybrid_tiny,
    mambaout_multiscale_tiny,
    DistillationWrapper
)
from models.mambaout import GatedCNNBlock


@pytest.fixture
def input_tensor():
    """Standard test input in BHWC format."""
    return torch.randn(2, 14, 14, 96)


@pytest.fixture
def small_input():
    """Smaller input for faster tests."""
    return torch.randn(1, 7, 7, 32)


class TestAttentionGatedBlock:
    def test_forward_shape(self, input_tensor):
        """Test that AttentionGatedBlock preserves shape."""
        B, H, W, C = input_tensor.shape
        block = AttentionGatedBlock(dim=C)
        output = block(input_tensor)
        assert output.shape == (B, H, W, C)

    def test_attention_computation(self, input_tensor):
        """Test that attention path is computed correctly."""
        block = AttentionGatedBlock(dim=96, attn_ratio=0.5, num_heads=4)
        with torch.no_grad():
            output = block(input_tensor)
        assert output.shape == input_tensor.shape
        assert not torch.isnan(output).any()

    def test_different_num_heads(self, small_input):
        """Test with different number of attention heads."""
        for num_heads in [2, 4, 8]:
            block = AttentionGatedBlock(dim=32, num_heads=num_heads, attn_ratio=0.5)
            output = block(small_input)
            assert output.shape == small_input.shape

    def test_pure_attention(self, small_input):
        """Test with attn_ratio=1.0 (pure attention, no conv)."""
        block = AttentionGatedBlock(dim=32, attn_ratio=1.0, num_heads=4)
        output = block(small_input)
        assert output.shape == small_input.shape

    def test_pure_conv(self, small_input):
        """Test with attn_ratio=0.0 (pure conv, no attention)."""
        block = AttentionGatedBlock(dim=32, attn_ratio=0.0, num_heads=4)
        output = block(small_input)
        assert output.shape == small_input.shape

    def test_gradient_flow(self, small_input):
        """Test that gradients flow through attention path."""
        block = AttentionGatedBlock(dim=32, attn_ratio=0.5, num_heads=4)
        small_input.requires_grad = True
        output = block(small_input)
        loss = output.sum()
        loss.backward()
        assert small_input.grad is not None


class TestMultiScaleGatedBlock:
    def test_forward_shape(self, input_tensor):
        """Test that MultiScaleGatedBlock preserves shape."""
        B, H, W, C = input_tensor.shape
        block = MultiScaleGatedBlock(dim=C, kernel_sizes=[3, 5, 7])
        output = block(input_tensor)
        assert output.shape == (B, H, W, C)

    def test_multiple_kernel_sizes(self, small_input):
        """Test with different kernel size combinations."""
        kernel_configs = [
            [3, 5],
            [3, 5, 7],
            [3, 5, 7, 9],
            [5]
        ]
        for kernel_sizes in kernel_configs:
            block = MultiScaleGatedBlock(dim=32, kernel_sizes=kernel_sizes)
            output = block(small_input)
            assert output.shape == small_input.shape

    def test_channel_splitting(self, input_tensor):
        """Test that channels are split correctly across scales."""
        block = MultiScaleGatedBlock(dim=96, kernel_sizes=[3, 5, 7])
        assert len(block.convs) == 3
        assert block.conv_dim_per_scale > 0

    def test_gradient_flow(self, small_input):
        """Test gradient flow through multi-scale convs."""
        block = MultiScaleGatedBlock(dim=32, kernel_sizes=[3, 5, 7])
        small_input.requires_grad = True
        output = block(small_input)
        loss = output.sum()
        loss.backward()
        assert small_input.grad is not None


class TestMambaOutVariant:
    def test_default_config(self):
        """Test that default config matches original MambaOut."""
        model = MambaOutVariant(
            depths=[3, 3, 9, 3],
            dims=[96, 192, 384, 576],
            num_classes=1000
        )
        x = torch.randn(1, 3, 224, 224)
        output = model(x)
        assert output.shape == (1, 1000)

    def test_mixed_block_types(self):
        """Test model with mixed block types per stage."""
        model = MambaOutVariant(
            depths=[2, 2, 2, 2],
            dims=[32, 64, 128, 256],
            block_types=[
                GatedCNNBlock,
                MultiScaleGatedBlock,
                AttentionGatedBlock,
                GatedCNNBlock
            ],
            block_kwargs=[
                {},
                {'kernel_sizes': [3, 5]},
                {'attn_ratio': 0.5, 'num_heads': 4},
                {}
            ],
            num_classes=10
        )
        x = torch.randn(1, 3, 224, 224)
        output = model(x)
        assert output.shape == (1, 10)

    def test_forward_features(self):
        """Test forward_features returns correct shape."""
        model = MambaOutVariant(depths=[2, 2], dims=[32, 64])
        x = torch.randn(1, 3, 224, 224)
        features = model.forward_features(x)
        # forward_features applies global average pooling -> (B, C)
        assert features.shape == (1, 64)

    def test_single_stage(self):
        """Test edge case with single stage."""
        model = MambaOutVariant(depths=[3], dims=[64], num_classes=10)
        x = torch.randn(1, 3, 224, 224)
        output = model(x)
        assert output.shape == (1, 10)

    def test_very_small_dims(self):
        """Test with very small dimensions."""
        model = MambaOutVariant(
            depths=[1, 1],
            dims=[16, 32],
            num_classes=5
        )
        x = torch.randn(1, 3, 64, 64)
        output = model(x)
        assert output.shape == (1, 5)


class TestModelConfigBuilder:
    def test_builder_pattern(self):
        """Test that builder pattern works correctly."""
        builder = ModelConfigBuilder()
        model = (builder
                 .set_depths([2, 2, 4, 2])
                 .set_dims([48, 96, 192, 384])
                 .set_drop_path_rate(0.1)
                 .build(num_classes=100))

        x = torch.randn(1, 3, 224, 224)
        output = model(x)
        assert output.shape == (1, 100)

    def test_preset_micro(self):
        """Test micro preset loads correctly."""
        builder = ModelConfigBuilder.from_preset('micro')
        assert builder.config['depths'] == [2, 2, 6, 2]
        assert builder.config['dims'] == [32, 64, 128, 192]

    def test_preset_large(self):
        """Test large preset loads correctly."""
        builder = ModelConfigBuilder.from_preset('large')
        assert builder.config['depths'] == [3, 5, 36, 3]
        assert builder.config['dims'] == [160, 320, 640, 960]

    def test_preset_hybrid(self):
        """Test hybrid_tiny preset has correct block types."""
        builder = ModelConfigBuilder.from_preset('hybrid_tiny')
        assert builder.config['block_types'][2] == AttentionGatedBlock
        assert builder.config['block_types'][3] == AttentionGatedBlock

    def test_preset_multiscale(self):
        """Test multiscale_tiny preset configuration."""
        builder = ModelConfigBuilder.from_preset('multiscale_tiny')
        assert all(bt == MultiScaleGatedBlock for bt in builder.config['block_types'])

    def test_build_produces_valid_model(self):
        """Test that build() produces a working model."""
        builder = ModelConfigBuilder.from_preset('micro')
        model = builder.build(num_classes=10)

        x = torch.randn(1, 3, 224, 224)
        output = model(x)
        assert output.shape == (1, 10)

    def test_set_block_type(self):
        """Test setting individual block types."""
        builder = ModelConfigBuilder()
        builder.set_block_type(0, MultiScaleGatedBlock, kernel_sizes=[3, 5])
        builder.set_block_type(1, AttentionGatedBlock, num_heads=8)

        model = builder.build()
        assert isinstance(model, MambaOutVariant)

    def test_invalid_preset(self):
        """Test that invalid preset raises error."""
        with pytest.raises(ValueError, match="Unknown preset"):
            ModelConfigBuilder.from_preset('nonexistent')


class TestPresetModels:
    def test_mambaout_micro(self):
        """Test mambaout_micro factory function."""
        model = mambaout_micro(num_classes=10)
        x = torch.randn(1, 3, 224, 224)
        output = model(x)
        assert output.shape == (1, 10)

    def test_mambaout_large(self):
        """Test mambaout_large factory function."""
        model = mambaout_large(num_classes=1000)
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (1, 1000)

    def test_mambaout_hybrid_tiny(self):
        """Test mambaout_hybrid_tiny with attention blocks."""
        model = mambaout_hybrid_tiny(num_classes=100)
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (1, 100)

    def test_mambaout_multiscale_tiny(self):
        """Test mambaout_multiscale_tiny with multi-scale convs."""
        model = mambaout_multiscale_tiny(num_classes=10)
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (1, 10)


class TestDistillationWrapper:
    @pytest.fixture
    def student_teacher_pair(self):
        """Create student and teacher models."""
        student = MambaOutVariant(
            depths=[2, 2, 4, 2],
            dims=[32, 64, 128, 256],
            num_classes=10
        )
        teacher = MambaOutVariant(
            depths=[3, 3, 9, 3],
            dims=[96, 192, 384, 576],
            num_classes=10
        )
        return student, teacher

    def test_forward_without_labels(self, student_teacher_pair):
        """Test distillation wrapper forward pass without labels."""
        student, teacher = student_teacher_pair
        wrapper = DistillationWrapper(student, teacher)

        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            output = wrapper(x)

        assert 'logits' in output
        assert 'distill_loss' in output
        assert 'task_loss' in output
        assert 'total_loss' in output
        assert output['logits'].shape == (2, 10)
        assert output['task_loss'] is None

    def test_forward_with_labels(self, student_teacher_pair):
        """Test distillation wrapper with labels."""
        student, teacher = student_teacher_pair
        wrapper = DistillationWrapper(student, teacher, temperature=3.0, alpha=0.7)

        x = torch.randn(2, 3, 224, 224)
        labels = torch.randint(0, 10, (2,))

        with torch.no_grad():
            output = wrapper(x, labels)

        assert output['task_loss'] is not None
        assert output['total_loss'].item() > 0

    def test_loss_computation(self, student_teacher_pair):
        """Test that losses are computed correctly."""
        student, teacher = student_teacher_pair
        wrapper = DistillationWrapper(student, teacher, temperature=4.0, alpha=0.5)

        x = torch.randn(2, 3, 224, 224)
        labels = torch.randint(0, 10, (2,))

        output = wrapper(x, labels)

        # Verify total loss is weighted combination
        expected_total = (
            wrapper.alpha * output['task_loss'] +
            (1 - wrapper.alpha) * output['distill_loss']
        )
        assert torch.allclose(output['total_loss'], expected_total)

    def test_teacher_frozen(self, student_teacher_pair):
        """Test that teacher parameters are frozen."""
        student, teacher = student_teacher_pair
        wrapper = DistillationWrapper(student, teacher)

        for param in wrapper.teacher.parameters():
            assert not param.requires_grad

    def test_gradient_flow_to_student(self, student_teacher_pair):
        """Test that gradients flow to student but not teacher."""
        student, teacher = student_teacher_pair
        wrapper = DistillationWrapper(student, teacher)

        x = torch.randn(1, 3, 224, 224)
        labels = torch.randint(0, 10, (1,))

        output = wrapper(x, labels)
        output['total_loss'].backward()

        # Check student has gradients
        student_has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in wrapper.student.parameters()
        )
        assert student_has_grad

        # Check teacher has no gradients
        teacher_has_grad = any(
            p.grad is not None
            for p in wrapper.teacher.parameters()
        )
        assert not teacher_has_grad


class TestEdgeCases:
    def test_different_input_sizes(self):
        """Test models work with different input resolutions."""
        model = mambaout_micro(num_classes=10)

        for size in [64, 128, 256]:
            x = torch.randn(1, 3, size, size)
            with torch.no_grad():
                output = model(x)
            assert output.shape == (1, 10)

    def test_batch_size_one(self):
        """Test with batch size of 1."""
        model = mambaout_micro(num_classes=10)
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (1, 10)

    def test_large_batch_size(self):
        """Test with larger batch size."""
        model = mambaout_micro(num_classes=10)
        x = torch.randn(16, 3, 224, 224)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (16, 10)


class TestGradientFlow:
    def test_attention_block_gradients(self):
        """Test gradients flow through AttentionGatedBlock."""
        block = AttentionGatedBlock(dim=64, attn_ratio=0.5, num_heads=4)
        x = torch.randn(2, 14, 14, 64, requires_grad=True)

        output = block(x)
        loss = output.sum()
        loss.backward()

        assert x.grad is not None
        assert not torch.isnan(x.grad).any()

    def test_multiscale_block_gradients(self):
        """Test gradients flow through MultiScaleGatedBlock."""
        block = MultiScaleGatedBlock(dim=64, kernel_sizes=[3, 5, 7])
        x = torch.randn(2, 14, 14, 64, requires_grad=True)

        output = block(x)
        loss = output.sum()
        loss.backward()

        assert x.grad is not None
        assert not torch.isnan(x.grad).any()

    def test_variant_model_gradients(self):
        """Test gradients flow through full MambaOutVariant."""
        model = MambaOutVariant(
            depths=[1, 1],
            dims=[32, 64],
            block_types=[AttentionGatedBlock, MultiScaleGatedBlock],
            block_kwargs=[
                {'attn_ratio': 0.5, 'num_heads': 4},
                {'kernel_sizes': [3, 5]}
            ],
            num_classes=10
        )

        x = torch.randn(1, 3, 224, 224, requires_grad=True)
        output = model(x)
        loss = output.sum()
        loss.backward()

        # Check that input has gradients
        assert x.grad is not None

        # Check that model parameters have gradients
        param_count = 0
        grad_count = 0
        for param in model.parameters():
            param_count += 1
            if param.grad is not None:
                grad_count += 1

        # Most parameters should have gradients
        assert grad_count > param_count * 0.9
