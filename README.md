# MambaOut Enhanced

Enhanced version of [MambaOut: Do We Really Need Mamba for Vision?](https://arxiv.org/abs/2405.07992) (CVPR 2025)

**Original repository:** [yuweihao/MambaOut](https://github.com/yuweihao/MambaOut)

This project extends the original MambaOut implementation with three powerful enhancement modules for architecture analysis, model variants, and comprehensive benchmarking.

## Features

### Module 1: Architecture Analysis (`mambaout_enhanced.analysis`)

Comprehensive toolkit for analyzing MambaOut model architectures.

**Key Classes:**
- `ModelAnalyzer`: Parameter counting with per-stage breakdown, FLOPs estimation, spatial dimension tracking, and detailed model summaries
- `GatingAnalyzer`: Analyze gating mechanism statistics, convolution ratio impact, and activation distributions
- `ArchitectureComparator`: Compare multiple models side-by-side with detailed metrics and ranking

**Capabilities:**
- Count parameters by stage (stem, stage_0-3, head) and by type (conv, linear, norm)
- Estimate FLOPs for convolution and linear layers
- Compute receptive field growth through stages
- Analyze gating activation patterns and conv ratios
- Generate comparison reports across multiple models

### Module 2: Model Variants (`mambaout_enhanced.variants`)

Build flexible MambaOut variants with hybrid blocks and architecture customization.

**Key Classes:**
- `AttentionGatedBlock`: Hybrid attention-gated convolution blocks with configurable attention ratio (splits channels between attention and gated CNN paths)
- `MultiScaleGatedBlock`: Multi-scale convolution with parallel kernels (3x, 5x, 7x by default)
- `MambaOutVariant`: Flexible model builder supporting mixed block types per stage
- `ModelConfigBuilder`: Builder pattern with presets (micro, large, hybrid, multiscale)
- `DistillationWrapper`: Knowledge distillation support for model compression

**Capabilities:**
- Mix block types across stages (GatedCNN, AttentionGated, MultiScale)
- Configure channel splits and attention ratios
- Stochastic depth and drop path support
- Pre-built configurations for common use cases
- Knowledge distillation for lightweight models

### Module 3: Benchmarking & Profiling (`mambaout_enhanced.benchmark`)

End-to-end benchmarking, profiling, and model export toolkit.

**Key Classes:**
- `InferenceBenchmark`: Measure latency and throughput across batch sizes with detailed statistics (mean, std, min, max, p50, p95, p99)
- `MemoryProfiler`: Model size, activation memory, and inference memory profiling
- `ModelExporter`: Export models to TorchScript and ONNX formats
- `ProfilingContext`: Layer-level profiling with bottleneck identification
- `BenchmarkSuite`: Multi-model comparison and automated ranking

**Capabilities:**
- Measure inference latency with configurable batch sizes
- Sustained throughput measurement
- Activation memory estimation via hooks
- Inference memory profiling
- TorchScript and ONNX export
- Layer-wise profiling with time and memory breakdown
- Compare and rank multiple models

## Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/Rlin1027/mambaout-enhanced.git
cd mambaout-enhanced
pip install torch timm
```

**Requirements:**
- PyTorch >= 1.9
- timm >= 0.6.0

## Quick Start

### Architecture Analysis

```python
import torch
from models.mambaout import mambaout_tiny
from mambaout_enhanced.analysis import ModelAnalyzer, ArchitectureComparator

# Load a model
model = mambaout_tiny(pretrained=False)

# Analyze architecture
analyzer = ModelAnalyzer(model)
params = analyzer.count_parameters()
print(f"Total parameters: {params['total']:,}")
print(f"By stage: {params['by_stage']}")

# Get FLOPs estimate
flops_info = analyzer.estimate_flops(input_size=(1, 3, 224, 224))
print(f"Total FLOPs: {flops_info['total']:,}")

# Compare multiple models
comparator = ArchitectureComparator()
comparator.add_model("mambaout_tiny", mambaout_tiny(pretrained=False))
comparator.add_model("mambaout_small", mambaout_small(pretrained=False))
report = comparator.compare()
print(report)
```

### Model Variants

```python
import torch
from mambaout_enhanced.variants import (
    AttentionGatedBlock, MultiScaleGatedBlock,
    MambaOutVariant, ModelConfigBuilder
)

# Build a hybrid model with attention-gated blocks
config = ModelConfigBuilder.preset('hybrid')
model = MambaOutVariant(
    depths=[3, 3, 9, 3],
    dims=[96, 192, 384, 576],
    block_types=config['block_types'],
    block_kwargs=config['block_kwargs']
)

# Test forward pass
x = torch.randn(1, 3, 224, 224)
output = model(x)
print(f"Output shape: {output.shape}")

# Use multi-scale variant
config = ModelConfigBuilder.preset('multiscale')
multiscale_model = MambaOutVariant(**config)
```

### Benchmarking & Profiling

```python
import torch
from models.mambaout import mambaout_tiny
from mambaout_enhanced.benchmark import (
    InferenceBenchmark, MemoryProfiler, BenchmarkSuite
)

model = mambaout_tiny(pretrained=False)

# Benchmark inference latency
benchmark = InferenceBenchmark(model, device='cpu', input_size=(1, 3, 224, 224))
benchmark.warmup(num_runs=10)
latency_results = benchmark.measure_latency(num_runs=100, batch_sizes=[1, 2, 4, 8])
print(f"Batch size 1 latency: {latency_results[1]['mean']:.2f}ms")

# Profile memory
profiler = MemoryProfiler(model)
model_size = profiler.measure_model_size()
print(f"Model size: {model_size['total_size_mb']:.2f} MB")

activation_memory = profiler.measure_activation_memory()
print(f"Activation memory: {activation_memory['total_activation_mb']:.2f} MB")

# Compare multiple models
suite = BenchmarkSuite(device='cpu')
suite.add_model('mambaout_tiny', mambaout_tiny(pretrained=False))
suite.add_model('mambaout_small', mambaout_small(pretrained=False))
ranking = suite.run_benchmarks(input_size=(1, 3, 224, 224))
print(ranking)
```

## Testing

Run the full test suite (113 tests):

```bash
python3 -m pytest tests/ -v
```

Test breakdown by module:
- **test_analysis.py**: 33 tests for architecture analysis tools
- **test_variants.py**: 38 tests for model variant builders
- **test_benchmark.py**: 42 tests for benchmarking and profiling

All tests verify:
- Correct parameter counting and FLOPs estimation
- Forward pass compatibility with various input shapes
- Memory profiling accuracy
- Model export functionality
- Multi-model comparison logic

## Citation

If you use this enhanced version, please cite the original MambaOut paper:

```bibtex
@inproceedings{yu2025mambaout,
  title={MambaOut: Do We Really Need Mamba for Vision?},
  author={Yu, Weihao and Wang, Chenxin and Qian, Chen and others},
  booktitle={IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2025}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.

## Related Work

- **Original MambaOut**: https://github.com/yuweihao/MambaOut
- **Vision Mamba**: https://github.com/hustvl/Vim
- **PyTorch Image Models (timm)**: https://github.com/huggingface/pytorch-image-models
