"""
Comprehensive tests for the benchmarking and profiling module.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
import torch
import torch.nn as nn
import tempfile
from mambaout_enhanced.benchmark import (
    InferenceBenchmark,
    MemoryProfiler,
    ModelExporter,
    ProfilingContext,
    BenchmarkSuite,
    format_number,
    get_device,
    estimate_batch_memory
)


@pytest.fixture
def simple_model():
    """Create a simple model for testing."""
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
            self.relu = nn.ReLU()
            self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(32, 10)

        def forward(self, x):
            x = self.relu(self.conv1(x))
            x = self.relu(self.conv2(x))
            x = self.pool(x)
            x = x.view(x.size(0), -1)
            x = self.fc(x)
            return x

    model = SimpleModel()
    model.eval()
    return model


@pytest.fixture
def tiny_model():
    """Create a very small model for testing."""
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 5)

        def forward(self, x):
            return self.fc(x.view(x.size(0), -1))

    model = TinyModel()
    model.eval()
    return model


class TestInferenceBenchmark:
    """Test InferenceBenchmark class."""

    def test_initialization(self, simple_model):
        """Test benchmark initialization."""
        bench = InferenceBenchmark(simple_model, device='cpu', input_size=(1, 3, 32, 32))
        assert bench.model is not None
        assert bench.device == 'cpu'
        assert bench.input_size == (1, 3, 32, 32)

    def test_create_input(self, simple_model):
        """Test input tensor creation."""
        bench = InferenceBenchmark(simple_model, input_size=(1, 3, 32, 32))
        inp = bench._create_input(batch_size=4)
        assert inp.shape == (4, 3, 32, 32)
        assert inp.device.type == 'cpu'

    def test_warmup_runs(self, simple_model):
        """Test warmup execution."""
        bench = InferenceBenchmark(simple_model, input_size=(1, 3, 32, 32))
        # Should not raise any errors
        bench.warmup(num_runs=3)

    def test_measure_latency_single_batch(self, simple_model):
        """Test latency measurement for single batch size."""
        bench = InferenceBenchmark(simple_model, input_size=(1, 3, 32, 32))
        bench.warmup(3)
        results = bench.measure_latency(num_runs=5, batch_sizes=[1])

        assert 1 in results
        assert 'mean' in results[1]
        assert 'std' in results[1]
        assert 'min' in results[1]
        assert 'max' in results[1]
        assert 'p50' in results[1]
        assert 'p95' in results[1]
        assert 'p99' in results[1]

        # All values should be positive
        assert results[1]['mean'] > 0
        assert results[1]['min'] > 0
        assert results[1]['max'] >= results[1]['min']

    def test_measure_latency_multiple_batches(self, simple_model):
        """Test latency measurement for multiple batch sizes."""
        bench = InferenceBenchmark(simple_model, input_size=(1, 3, 32, 32))
        results = bench.measure_latency(num_runs=3, batch_sizes=[1, 2, 4])

        assert len(results) == 3
        assert 1 in results
        assert 2 in results
        assert 4 in results

        # Larger batches should generally take longer
        assert results[4]['mean'] > 0

    def test_measure_throughput(self, simple_model):
        """Test throughput measurement."""
        bench = InferenceBenchmark(simple_model, input_size=(1, 3, 32, 32))
        results = bench.measure_throughput(duration_seconds=0.5, batch_size=1)

        assert 'images_per_second' in results
        assert 'batches_per_second' in results
        assert 'total_images' in results

        assert results['images_per_second'] > 0
        assert results['batches_per_second'] > 0
        assert results['total_images'] > 0

    def test_throughput_different_batch_sizes(self, simple_model):
        """Test throughput with different batch sizes."""
        bench = InferenceBenchmark(simple_model, input_size=(1, 3, 32, 32))

        results_bs1 = bench.measure_throughput(duration_seconds=0.3, batch_size=1)
        results_bs4 = bench.measure_throughput(duration_seconds=0.3, batch_size=4)

        # Batch size 4 should process more images per second
        assert results_bs4['images_per_second'] > results_bs1['images_per_second']


class TestMemoryProfiler:
    """Test MemoryProfiler class."""

    def test_measure_model_size(self, simple_model):
        """Test model size measurement."""
        profiler = MemoryProfiler(simple_model)
        results = profiler.measure_model_size()

        assert 'total_params' in results
        assert 'total_size_mb' in results
        assert 'by_dtype' in results

        assert results['total_params'] > 0
        assert results['total_size_mb'] > 0
        assert len(results['by_dtype']) > 0

    def test_model_size_calculation_accuracy(self, tiny_model):
        """Test accurate parameter counting."""
        profiler = MemoryProfiler(tiny_model)
        results = profiler.measure_model_size()

        # TinyModel: Linear(10, 5) = 10*5 + 5 (bias) = 55 params
        assert results['total_params'] == 55

    def test_measure_activation_memory(self, simple_model):
        """Test activation memory measurement."""
        profiler = MemoryProfiler(simple_model)
        results = profiler.measure_activation_memory(input_size=(1, 3, 32, 32))

        assert 'total_activation_mb' in results
        assert 'peak_activation_mb' in results
        assert 'by_stage' in results

        assert results['total_activation_mb'] > 0
        assert results['peak_activation_mb'] > 0
        assert len(results['by_stage']) > 0

    def test_measure_inference_memory(self, simple_model):
        """Test inference memory measurement."""
        profiler = MemoryProfiler(simple_model)
        results = profiler.measure_inference_memory(input_size=(1, 3, 32, 32))

        assert 'input_mb' in results
        assert 'model_mb' in results
        assert 'activation_mb' in results
        assert 'total_mb' in results

        assert results['input_mb'] > 0
        assert results['model_mb'] > 0
        assert results['activation_mb'] > 0
        assert results['total_mb'] > 0

        # Total should be sum of components
        expected_total = results['input_mb'] + results['model_mb'] + results['activation_mb']
        assert abs(results['total_mb'] - expected_total) < 0.01

    def test_generate_memory_report(self, simple_model):
        """Test memory report generation."""
        profiler = MemoryProfiler(simple_model)
        report = profiler.generate_memory_report()

        assert isinstance(report, str)
        assert len(report) > 0
        assert 'MEMORY PROFILE REPORT' in report
        assert 'Model Parameters' in report
        assert 'Activation Memory' in report
        assert 'Inference Memory' in report


class TestModelExporter:
    """Test ModelExporter class."""

    def test_torchscript_trace_export(self, simple_model, tmp_path):
        """Test TorchScript export with tracing."""
        exporter = ModelExporter(simple_model, input_size=(1, 3, 32, 32))
        output_path = tmp_path / "model_traced.pt"

        result_path = exporter.to_torchscript(str(output_path), method='trace')
        assert result_path == str(output_path)
        assert output_path.exists()

    def test_torchscript_script_export(self, simple_model, tmp_path):
        """Test TorchScript export with scripting."""
        exporter = ModelExporter(simple_model, input_size=(1, 3, 32, 32))
        output_path = tmp_path / "model_scripted.pt"

        result_path = exporter.to_torchscript(str(output_path), method='script')
        assert result_path == str(output_path)
        assert output_path.exists()

    def test_torchscript_invalid_method(self, simple_model, tmp_path):
        """Test TorchScript export with invalid method."""
        exporter = ModelExporter(simple_model)
        output_path = tmp_path / "model.pt"

        with pytest.raises(ValueError, match="Unknown method"):
            exporter.to_torchscript(str(output_path), method='invalid')

    def test_onnx_export_requires_package(self, simple_model, tmp_path):
        """Test ONNX export handles missing package."""
        exporter = ModelExporter(simple_model, input_size=(1, 3, 32, 32))
        output_path = tmp_path / "model.onnx"

        # Try to export - will fail if onnx not installed
        try:
            result_path = exporter.to_onnx(str(output_path))
            # If successful, verify file exists
            assert output_path.exists()
        except ImportError as e:
            # Expected if onnx not installed
            assert "onnx" in str(e).lower()

    def test_validate_torchscript_export(self, simple_model, tmp_path):
        """Test TorchScript export validation."""
        exporter = ModelExporter(simple_model, input_size=(1, 3, 32, 32))
        output_path = tmp_path / "model.pt"

        exporter.to_torchscript(str(output_path), method='trace')
        results = exporter.validate_export(str(output_path), format='torchscript')

        assert 'max_diff' in results
        assert 'mean_diff' in results
        assert 'matching' in results

        # Should match closely
        assert results['max_diff'] < 1e-4
        assert results['matching'] is True

    def test_validate_export_invalid_format(self, simple_model, tmp_path):
        """Test validation with invalid format."""
        exporter = ModelExporter(simple_model)

        with pytest.raises(ValueError, match="Unknown format"):
            exporter.validate_export("dummy_path.pt", format='invalid')


class TestProfilingContext:
    """Test ProfilingContext class."""

    def test_context_manager_basic(self, simple_model):
        """Test profiling context manager basic usage."""
        inp = torch.randn(1, 3, 32, 32)

        with ProfilingContext(simple_model) as profiler:
            with torch.no_grad():
                _ = simple_model(inp)

        report = profiler.report()
        assert 'wall_time_ms' in report
        assert 'forward_passes' in report
        assert 'layer_times' in report
        assert 'bottleneck_layers' in report

    def test_profiling_disabled(self, simple_model):
        """Test profiling when disabled."""
        inp = torch.randn(1, 3, 32, 32)

        with ProfilingContext(simple_model, enabled=False) as profiler:
            with torch.no_grad():
                _ = simple_model(inp)

        report = profiler.report()
        assert report == {}

    def test_forward_pass_counting(self, simple_model):
        """Test forward pass counting."""
        inp = torch.randn(1, 3, 32, 32)

        with ProfilingContext(simple_model) as profiler:
            with torch.no_grad():
                for _ in range(5):
                    _ = simple_model(inp)

        report = profiler.report()
        assert report['forward_passes'] == 5

    def test_layer_timing_collection(self, simple_model):
        """Test layer timing collection."""
        inp = torch.randn(1, 3, 32, 32)

        with ProfilingContext(simple_model) as profiler:
            with torch.no_grad():
                _ = simple_model(inp)

        report = profiler.report()
        assert len(report['layer_times']) > 0

        # All times should be positive
        for layer_name, time_ms in report['layer_times'].items():
            assert time_ms > 0

    def test_bottleneck_identification(self, simple_model):
        """Test bottleneck layer identification."""
        inp = torch.randn(1, 3, 32, 32)

        with ProfilingContext(simple_model) as profiler:
            with torch.no_grad():
                _ = simple_model(inp)

        report = profiler.report()
        bottlenecks = report['bottleneck_layers']

        assert len(bottlenecks) <= 5

        if len(bottlenecks) > 0:
            assert 'layer' in bottlenecks[0]
            assert 'avg_time_ms' in bottlenecks[0]

            # Should be sorted by time (descending)
            if len(bottlenecks) > 1:
                assert bottlenecks[0]['avg_time_ms'] >= bottlenecks[1]['avg_time_ms']

    def test_wall_time_measurement(self, simple_model):
        """Test wall time measurement."""
        inp = torch.randn(1, 3, 32, 32)

        with ProfilingContext(simple_model) as profiler:
            with torch.no_grad():
                _ = simple_model(inp)

        report = profiler.report()
        assert report['wall_time_ms'] > 0


class TestBenchmarkSuite:
    """Test BenchmarkSuite class."""

    def test_add_model(self, simple_model, tiny_model):
        """Test adding models to suite."""
        suite = BenchmarkSuite()
        suite.add_model('simple', simple_model, input_size=(1, 3, 32, 32))
        suite.add_model('tiny', tiny_model, input_size=(1, 10, 1, 1))

        assert 'simple' in suite.models
        assert 'tiny' in suite.models

    def test_run_all(self, simple_model, tiny_model):
        """Test running all benchmarks."""
        suite = BenchmarkSuite()
        suite.add_model('simple', simple_model, input_size=(1, 3, 32, 32))
        suite.add_model('tiny', tiny_model, input_size=(1, 10, 1, 1))

        results = suite.run_all(num_runs=3)

        assert 'simple' in results
        assert 'tiny' in results

        for name in ['simple', 'tiny']:
            assert 'params' in results[name]
            assert 'size_mb' in results[name]
            assert 'latency_ms' in results[name]
            assert 'throughput_ips' in results[name]
            assert 'activation_mb' in results[name]

    def test_generate_comparison_table(self, simple_model, tiny_model):
        """Test comparison table generation."""
        suite = BenchmarkSuite()
        suite.add_model('simple', simple_model, input_size=(1, 3, 32, 32))
        suite.add_model('tiny', tiny_model, input_size=(1, 10, 1, 1))

        suite.run_all(num_runs=3)
        table = suite.generate_comparison_table()

        assert isinstance(table, str)
        assert 'Model' in table
        assert 'Params' in table
        assert 'Latency' in table
        assert 'Throughput' in table
        assert 'simple' in table
        assert 'tiny' in table

    def test_generate_table_no_results(self):
        """Test table generation with no results."""
        suite = BenchmarkSuite()
        table = suite.generate_comparison_table()

        assert 'No results available' in table

    def test_rank_by_latency(self, simple_model, tiny_model):
        """Test ranking by latency."""
        suite = BenchmarkSuite()
        suite.add_model('simple', simple_model, input_size=(1, 3, 32, 32))
        suite.add_model('tiny', tiny_model, input_size=(1, 10, 1, 1))

        suite.run_all(num_runs=3)
        ranked = suite.rank_by(metric='latency')

        assert len(ranked) == 2
        assert isinstance(ranked[0], tuple)
        assert ranked[0][0] in ['simple', 'tiny']

        # Should be sorted ascending
        assert ranked[0][1] <= ranked[1][1]

    def test_rank_by_throughput(self, simple_model, tiny_model):
        """Test ranking by throughput."""
        suite = BenchmarkSuite()
        suite.add_model('simple', simple_model, input_size=(1, 3, 32, 32))
        suite.add_model('tiny', tiny_model, input_size=(1, 10, 1, 1))

        suite.run_all(num_runs=3)
        ranked = suite.rank_by(metric='throughput')

        assert len(ranked) == 2
        # Should be sorted descending for throughput
        assert ranked[0][1] >= ranked[1][1]

    def test_rank_by_params(self, simple_model, tiny_model):
        """Test ranking by parameters."""
        suite = BenchmarkSuite()
        suite.add_model('simple', simple_model, input_size=(1, 3, 32, 32))
        suite.add_model('tiny', tiny_model, input_size=(1, 10, 1, 1))

        suite.run_all(num_runs=3)
        ranked = suite.rank_by(metric='params')

        assert len(ranked) == 2
        # Tiny model should have fewer params
        assert ranked[0][0] == 'tiny'

    def test_rank_invalid_metric(self, simple_model):
        """Test ranking with invalid metric."""
        suite = BenchmarkSuite()
        suite.add_model('simple', simple_model)
        suite.run_all(num_runs=3)

        with pytest.raises(ValueError, match="Unknown metric"):
            suite.rank_by(metric='invalid')


class TestHelperFunctions:
    """Test helper functions."""

    def test_format_number_billions(self):
        """Test formatting billions."""
        assert format_number(1.5e9) == "1.5B"
        assert format_number(3.7e9) == "3.7B"

    def test_format_number_millions(self):
        """Test formatting millions."""
        assert format_number(1.2e6) == "1.2M"
        assert format_number(5.8e6) == "5.8M"

    def test_format_number_thousands(self):
        """Test formatting thousands."""
        assert format_number(1.5e3) == "1.5K"
        assert format_number(9.9e3) == "9.9K"

    def test_format_number_small(self):
        """Test formatting small numbers."""
        assert format_number(42) == "42.0"
        assert format_number(123.45) == "123.5"

    def test_get_device(self):
        """Test device detection."""
        device = get_device()
        assert device in ['cpu', 'cuda', 'mps']

    def test_estimate_batch_memory(self, simple_model):
        """Test batch memory estimation."""
        mem_bs1 = estimate_batch_memory(simple_model, batch_size=1, input_size=(1, 3, 32, 32))
        mem_bs4 = estimate_batch_memory(simple_model, batch_size=4, input_size=(1, 3, 32, 32))

        assert mem_bs1 > 0
        assert mem_bs4 > mem_bs1

        # Should scale roughly linearly with batch size
        ratio = mem_bs4 / mem_bs1
        assert 1.0 < ratio < 10.0  # Reasonable range


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_very_small_model(self):
        """Test with minimal model."""
        class MinimalModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(1, 1)

            def forward(self, x):
                return self.linear(x.view(x.size(0), -1))

        model = MinimalModel()
        model.eval()

        bench = InferenceBenchmark(model, input_size=(1, 1, 1, 1))
        results = bench.measure_latency(num_runs=3, batch_sizes=[1])

        assert 1 in results
        assert results[1]['mean'] > 0

    def test_batch_size_one(self, simple_model):
        """Test with batch size 1."""
        bench = InferenceBenchmark(simple_model, input_size=(1, 3, 32, 32))
        results = bench.measure_latency(num_runs=3, batch_sizes=[1])

        assert 1 in results
        assert results[1]['mean'] > 0

    def test_short_duration_throughput(self, simple_model):
        """Test throughput with very short duration."""
        bench = InferenceBenchmark(simple_model, input_size=(1, 3, 32, 32))
        results = bench.measure_throughput(duration_seconds=0.1, batch_size=1)

        assert results['images_per_second'] > 0
        assert results['total_images'] >= 1

    def test_empty_suite_ranking(self):
        """Test ranking with empty suite."""
        suite = BenchmarkSuite()
        ranked = suite.rank_by(metric='latency')

        assert ranked == []
