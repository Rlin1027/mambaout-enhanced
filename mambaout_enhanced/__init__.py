"""
MambaOut Enhanced - Architecture Analysis, Model Variants & Benchmarking Toolkit

Enhanced version of MambaOut (CVPR 2025: "Do We Really Need Mamba for Vision?")
Original: https://github.com/yuweihao/MambaOut

Modules:
    - analysis: Architecture analysis, FLOPs estimation, gating analysis
    - variants: New model variants, hybrid attention-gated blocks, model builder
    - benchmark: Inference benchmarking, memory profiling, model export
"""

__version__ = "1.0.0"

from .analysis import ModelAnalyzer, GatingAnalyzer, ArchitectureComparator
from .variants import (
    AttentionGatedBlock,
    MultiScaleGatedBlock,
    MambaOutVariant,
    ModelConfigBuilder,
    DistillationWrapper,
)
from .benchmark import (
    InferenceBenchmark,
    MemoryProfiler,
    ModelExporter,
    ProfilingContext,
    BenchmarkSuite,
)
