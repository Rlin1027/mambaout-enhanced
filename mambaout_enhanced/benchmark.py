"""
Comprehensive benchmarking and profiling toolkit for MambaOut models.

This module provides tools for:
- Inference latency and throughput measurement
- Memory profiling (model size, activations, inference memory)
- Model export to TorchScript and ONNX
- Layer-level profiling with bottleneck identification
- Multi-model comparison and ranking
"""

import time
import torch
import torch.nn as nn
from contextlib import contextmanager
from typing import Dict, List, Tuple, Optional, Any
import os


class InferenceBenchmark:
    """Benchmark inference latency and throughput for PyTorch models."""

    def __init__(self, model: nn.Module, device: str = 'cpu', input_size: Tuple[int, int, int, int] = (1, 3, 224, 224)):
        """
        Initialize inference benchmark.

        Args:
            model: PyTorch model to benchmark
            device: Device to run on ('cpu', 'cuda', 'mps')
            input_size: Input tensor shape (batch, channels, height, width)
        """
        self.model = model
        self.device = device
        self.input_size = input_size
        self.model.to(device)
        self.model.eval()

    def _create_input(self, batch_size: int) -> torch.Tensor:
        """Create random input tensor."""
        size = (batch_size, self.input_size[1], self.input_size[2], self.input_size[3])
        return torch.randn(size, device=self.device)

    def warmup(self, num_runs: int = 10):
        """Warmup the model with several inference runs."""
        inp = self._create_input(1)
        with torch.no_grad():
            for _ in range(num_runs):
                _ = self.model(inp)

        # Synchronize if using GPU
        if self.device in ['cuda', 'mps'] and torch.cuda.is_available():
            torch.cuda.synchronize()

    def measure_latency(self, num_runs: int = 100, batch_sizes: List[int] = [1, 2, 4, 8]) -> Dict[int, Dict[str, float]]:
        """
        Measure inference latency for different batch sizes.

        Args:
            num_runs: Number of inference runs per batch size
            batch_sizes: List of batch sizes to test

        Returns:
            Dict mapping batch_size -> {mean, std, min, max, p50, p95, p99} in milliseconds
        """
        results = {}

        for batch_size in batch_sizes:
            inp = self._create_input(batch_size)
            times = []

            with torch.no_grad():
                for _ in range(num_runs):
                    if self.device in ['cuda', 'mps'] and torch.cuda.is_available():
                        torch.cuda.synchronize()

                    start = time.perf_counter()
                    _ = self.model(inp)

                    if self.device in ['cuda', 'mps'] and torch.cuda.is_available():
                        torch.cuda.synchronize()

                    end = time.perf_counter()
                    times.append((end - start) * 1000)  # Convert to ms

            times_tensor = torch.tensor(times)
            results[batch_size] = {
                'mean': float(times_tensor.mean()),
                'std': float(times_tensor.std()),
                'min': float(times_tensor.min()),
                'max': float(times_tensor.max()),
                'p50': float(torch.quantile(times_tensor, 0.50)),
                'p95': float(torch.quantile(times_tensor, 0.95)),
                'p99': float(torch.quantile(times_tensor, 0.99))
            }

        return results

    def measure_throughput(self, duration_seconds: float = 5, batch_size: int = 1) -> Dict[str, float]:
        """
        Measure sustained throughput over a duration.

        Args:
            duration_seconds: How long to run the benchmark
            batch_size: Batch size to use

        Returns:
            Dict with images_per_second, batches_per_second, total_images
        """
        inp = self._create_input(batch_size)
        total_batches = 0

        with torch.no_grad():
            start_time = time.perf_counter()
            end_time = start_time + duration_seconds

            while time.perf_counter() < end_time:
                _ = self.model(inp)
                total_batches += 1

                if self.device in ['cuda', 'mps'] and torch.cuda.is_available():
                    torch.cuda.synchronize()

        actual_duration = time.perf_counter() - start_time
        total_images = total_batches * batch_size

        return {
            'images_per_second': total_images / actual_duration,
            'batches_per_second': total_batches / actual_duration,
            'total_images': total_images
        }


class MemoryProfiler:
    """Profile memory usage of PyTorch models."""

    def __init__(self, model: nn.Module):
        """
        Initialize memory profiler.

        Args:
            model: PyTorch model to profile
        """
        self.model = model
        self.activation_hooks = []
        self.activation_sizes = []

    def measure_model_size(self) -> Dict[str, Any]:
        """
        Measure model parameter count and size.

        Returns:
            Dict with total_params, total_size_mb, by_dtype
        """
        total_params = 0
        dtype_params = {}

        for param in self.model.parameters():
            num_params = param.numel()
            total_params += num_params

            dtype = str(param.dtype)
            if dtype not in dtype_params:
                dtype_params[dtype] = 0
            dtype_params[dtype] += num_params

        # Calculate size in MB (assuming float32 = 4 bytes)
        bytes_per_param = 4  # float32
        total_size_mb = (total_params * bytes_per_param) / (1024 ** 2)

        by_dtype = {}
        for dtype, count in dtype_params.items():
            by_dtype[dtype] = {
                'params': count,
                'size_mb': (count * bytes_per_param) / (1024 ** 2)
            }

        return {
            'total_params': total_params,
            'total_size_mb': total_size_mb,
            'by_dtype': by_dtype
        }

    def measure_activation_memory(self, input_size: Tuple[int, int, int, int] = (1, 3, 224, 224)) -> Dict[str, Any]:
        """
        Estimate activation memory by hooking into forward pass.

        Args:
            input_size: Input tensor shape

        Returns:
            Dict with total_activation_mb, peak_activation_mb, by_stage
        """
        self.activation_sizes = []
        stage_activations = {}

        def hook_fn(name):
            def hook(module, input, output):
                if isinstance(output, torch.Tensor):
                    size_mb = (output.numel() * 4) / (1024 ** 2)  # float32
                    self.activation_sizes.append(size_mb)
                    if name not in stage_activations:
                        stage_activations[name] = []
                    stage_activations[name].append(size_mb)
            return hook

        # Register hooks
        handles = []
        for name, module in self.model.named_modules():
            if len(list(module.children())) == 0:  # Leaf modules only
                handle = module.register_forward_hook(hook_fn(name))
                handles.append(handle)

        # Forward pass - ensure input is on same device as model
        device = next(self.model.parameters()).device if len(list(self.model.parameters())) > 0 else torch.device('cpu')
        inp = torch.randn(input_size, device=device)
        with torch.no_grad():
            _ = self.model(inp)

        # Remove hooks
        for handle in handles:
            handle.remove()

        total_activation_mb = sum(self.activation_sizes)
        peak_activation_mb = max(self.activation_sizes) if self.activation_sizes else 0

        by_stage = {}
        for name, sizes in stage_activations.items():
            by_stage[name] = sum(sizes)

        return {
            'total_activation_mb': total_activation_mb,
            'peak_activation_mb': peak_activation_mb,
            'by_stage': by_stage
        }

    def measure_inference_memory(self, input_size: Tuple[int, int, int, int] = (1, 3, 224, 224)) -> Dict[str, float]:
        """
        Track total memory usage during inference.

        Args:
            input_size: Input tensor shape

        Returns:
            Dict with input_mb, model_mb, activation_mb, total_mb
        """
        # Input memory
        input_mb = (input_size[0] * input_size[1] * input_size[2] * input_size[3] * 4) / (1024 ** 2)

        # Model memory
        model_info = self.measure_model_size()
        model_mb = model_info['total_size_mb']

        # Activation memory (already handles device placement)
        activation_info = self.measure_activation_memory(input_size)
        activation_mb = activation_info['total_activation_mb']

        total_mb = input_mb + model_mb + activation_mb

        return {
            'input_mb': input_mb,
            'model_mb': model_mb,
            'activation_mb': activation_mb,
            'total_mb': total_mb
        }

    def generate_memory_report(self) -> str:
        """Generate human-readable memory breakdown."""
        model_info = self.measure_model_size()
        activation_info = self.measure_activation_memory()
        inference_info = self.measure_inference_memory()

        report = []
        report.append("=" * 60)
        report.append("MEMORY PROFILE REPORT")
        report.append("=" * 60)
        report.append("")

        report.append("Model Parameters:")
        report.append(f"  Total Parameters: {format_number(model_info['total_params'])}")
        report.append(f"  Model Size: {model_info['total_size_mb']:.2f} MB")
        report.append("")

        report.append("Activation Memory:")
        report.append(f"  Total Activations: {activation_info['total_activation_mb']:.2f} MB")
        report.append(f"  Peak Activation: {activation_info['peak_activation_mb']:.2f} MB")
        report.append("")

        report.append("Inference Memory (Batch=1, 224x224):")
        report.append(f"  Input: {inference_info['input_mb']:.2f} MB")
        report.append(f"  Model: {inference_info['model_mb']:.2f} MB")
        report.append(f"  Activations: {inference_info['activation_mb']:.2f} MB")
        report.append(f"  Total: {inference_info['total_mb']:.2f} MB")
        report.append("")
        report.append("=" * 60)

        return "\n".join(report)


class ModelExporter:
    """Export PyTorch models to various formats."""

    def __init__(self, model: nn.Module, input_size: Tuple[int, int, int, int] = (1, 3, 224, 224)):
        """
        Initialize model exporter.

        Args:
            model: PyTorch model to export
            input_size: Input tensor shape for tracing
        """
        self.model = model
        self.input_size = input_size
        self.model.eval()

    def to_torchscript(self, path: str, method: str = 'trace') -> str:
        """
        Export to TorchScript.

        Args:
            path: Output file path
            method: 'trace' or 'script'

        Returns:
            Path to saved file
        """
        # Get model device
        device = next(self.model.parameters()).device if len(list(self.model.parameters())) > 0 else torch.device('cpu')
        example_input = torch.randn(self.input_size, device=device)

        if method == 'trace':
            with torch.no_grad():
                traced = torch.jit.trace(self.model, example_input)
        elif method == 'script':
            traced = torch.jit.script(self.model)
        else:
            raise ValueError(f"Unknown method: {method}. Use 'trace' or 'script'")

        traced.save(path)
        return path

    def to_onnx(self, path: str, opset_version: int = 13, dynamic_batch: bool = True) -> str:
        """
        Export to ONNX format.

        Args:
            path: Output file path
            opset_version: ONNX opset version
            dynamic_batch: Whether to use dynamic batch dimension

        Returns:
            Path to saved file
        """
        try:
            import onnx
        except ImportError:
            raise ImportError(
                "ONNX export requires the 'onnx' package. "
                "Install it with: pip install onnx"
            )

        # Get model device
        device = next(self.model.parameters()).device if len(list(self.model.parameters())) > 0 else torch.device('cpu')
        example_input = torch.randn(self.input_size, device=device)

        dynamic_axes = None
        if dynamic_batch:
            dynamic_axes = {'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}

        with torch.no_grad():
            torch.onnx.export(
                self.model,
                example_input,
                path,
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes=dynamic_axes
            )

        return path

    def validate_export(self, path: str, format: str = 'torchscript') -> Dict[str, Any]:
        """
        Validate exported model by comparing outputs.

        Args:
            path: Path to exported model
            format: 'torchscript' or 'onnx'

        Returns:
            Dict with max_diff, mean_diff, matching
        """
        # Get model device
        device = next(self.model.parameters()).device if len(list(self.model.parameters())) > 0 else torch.device('cpu')
        example_input = torch.randn(self.input_size, device=device)

        # Get original output
        with torch.no_grad():
            original_output = self.model(example_input)

        # Load and run exported model
        if format == 'torchscript':
            loaded_model = torch.jit.load(path)
            loaded_model.to(device)
            with torch.no_grad():
                exported_output = loaded_model(example_input)
        elif format == 'onnx':
            try:
                import onnx
                import onnxruntime as ort
            except ImportError:
                raise ImportError(
                    "ONNX validation requires 'onnx' and 'onnxruntime'. "
                    "Install with: pip install onnx onnxruntime"
                )

            ort_session = ort.InferenceSession(path)
            exported_output = ort_session.run(
                None,
                {'input': example_input.cpu().numpy()}
            )[0]
            exported_output = torch.from_numpy(exported_output)
        else:
            raise ValueError(f"Unknown format: {format}")

        # Compare outputs
        if isinstance(exported_output, torch.Tensor):
            diff = torch.abs(original_output.cpu() - exported_output.cpu())
            max_diff = float(diff.max())
            mean_diff = float(diff.mean())
            matching = max_diff < 1e-5
        else:
            max_diff = 0.0
            mean_diff = 0.0
            matching = False

        return {
            'max_diff': max_diff,
            'mean_diff': mean_diff,
            'matching': matching
        }


class ProfilingContext:
    """Context manager for layer-level profiling."""

    def __init__(self, model: nn.Module, enabled: bool = True):
        """
        Initialize profiling context.

        Args:
            model: Model to profile
            enabled: Whether profiling is enabled
        """
        self.model = model
        self.enabled = enabled
        self.start_time = None
        self.forward_count = 0
        self.layer_times = {}
        self.layer_start_times = {}
        self.handles = []

    def __enter__(self):
        """Start profiling."""
        if not self.enabled:
            return self

        self.start_time = time.perf_counter()
        self.forward_count = 0
        self.layer_times = {}

        # Register hooks for timing
        def make_pre_hook(name):
            def pre_hook(module, input):
                self.layer_start_times[name] = time.perf_counter()
            return pre_hook

        def make_post_hook(name):
            def post_hook(module, input, output):
                if name in self.layer_start_times:
                    elapsed = time.perf_counter() - self.layer_start_times[name]
                    if name not in self.layer_times:
                        self.layer_times[name] = []
                    self.layer_times[name].append(elapsed * 1000)  # ms
            return post_hook

        for name, module in self.model.named_modules():
            if len(list(module.children())) == 0:  # Leaf modules only
                pre_handle = module.register_forward_pre_hook(make_pre_hook(name))
                post_handle = module.register_forward_hook(make_post_hook(name))
                self.handles.extend([pre_handle, post_handle])

        # Hook to count forward passes
        def count_hook(module, input, output):
            self.forward_count += 1

        root_handle = self.model.register_forward_hook(count_hook)
        self.handles.append(root_handle)

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Stop profiling."""
        if not self.enabled:
            return

        # Remove all hooks
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def report(self) -> Dict[str, Any]:
        """
        Generate profiling report.

        Returns:
            Dict with wall_time_ms, forward_passes, layer_times, bottleneck_layers
        """
        if not self.enabled:
            return {}

        wall_time_ms = (time.perf_counter() - self.start_time) * 1000 if self.start_time else 0

        # Compute average layer times
        avg_layer_times = {}
        for name, times in self.layer_times.items():
            avg_layer_times[name] = sum(times) / len(times) if times else 0

        # Find bottleneck layers (top 5 slowest)
        sorted_layers = sorted(avg_layer_times.items(), key=lambda x: x[1], reverse=True)
        bottleneck_layers = [
            {'layer': name, 'avg_time_ms': time_ms}
            for name, time_ms in sorted_layers[:5]
        ]

        return {
            'wall_time_ms': wall_time_ms,
            'forward_passes': self.forward_count,
            'layer_times': avg_layer_times,
            'bottleneck_layers': bottleneck_layers
        }


class BenchmarkSuite:
    """Suite for comparing multiple models."""

    def __init__(self):
        """Initialize benchmark suite."""
        self.models = {}
        self.results = {}

    def add_model(self, name: str, model: nn.Module, input_size: Tuple[int, int, int, int] = (1, 3, 224, 224)):
        """
        Register a model for benchmarking.

        Args:
            name: Model name
            model: PyTorch model
            input_size: Input tensor shape
        """
        self.models[name] = {
            'model': model,
            'input_size': input_size
        }

    def run_all(self, num_runs: int = 50) -> Dict[str, Dict[str, Any]]:
        """
        Run all benchmarks on all models.

        Args:
            num_runs: Number of runs for latency measurement

        Returns:
            Dict mapping model_name -> results
        """
        device = get_device()

        for name, info in self.models.items():
            model = info['model']
            input_size = info['input_size']

            # Latency
            bench = InferenceBenchmark(model, device, input_size)
            bench.warmup(10)
            latency = bench.measure_latency(num_runs, batch_sizes=[1])

            # Throughput
            throughput = bench.measure_throughput(duration_seconds=2, batch_size=1)

            # Memory
            profiler = MemoryProfiler(model)
            model_size = profiler.measure_model_size()
            activation_mem = profiler.measure_activation_memory(input_size)

            self.results[name] = {
                'params': model_size['total_params'],
                'size_mb': model_size['total_size_mb'],
                'latency_ms': latency[1]['mean'],
                'throughput_ips': throughput['images_per_second'],
                'activation_mb': activation_mem['total_activation_mb']
            }

        return self.results

    def generate_comparison_table(self) -> str:
        """Generate ASCII table comparing all models."""
        if not self.results:
            return "No results available. Run run_all() first."

        # Header
        lines = []
        lines.append("=" * 100)
        lines.append(f"{'Model':<20} {'Params':<12} {'Size (MB)':<12} {'Latency (ms)':<15} {'Throughput (img/s)':<20} {'Act. Mem (MB)':<15}")
        lines.append("=" * 100)

        # Rows
        for name, results in self.results.items():
            lines.append(
                f"{name:<20} "
                f"{format_number(results['params']):<12} "
                f"{results['size_mb']:<12.2f} "
                f"{results['latency_ms']:<15.2f} "
                f"{results['throughput_ips']:<20.2f} "
                f"{results['activation_mb']:<15.2f}"
            )

        lines.append("=" * 100)
        return "\n".join(lines)

    def rank_by(self, metric: str = 'latency') -> List[Tuple[str, float]]:
        """
        Rank models by a metric.

        Args:
            metric: Metric to rank by ('latency', 'throughput', 'params', 'size')

        Returns:
            List of (model_name, metric_value) tuples, sorted
        """
        if not self.results:
            return []

        metric_map = {
            'latency': 'latency_ms',
            'throughput': 'throughput_ips',
            'params': 'params',
            'size': 'size_mb'
        }

        if metric not in metric_map:
            raise ValueError(f"Unknown metric: {metric}")

        key = metric_map[metric]
        ranked = [(name, results[key]) for name, results in self.results.items()]

        # Sort ascending for latency/size/params, descending for throughput
        reverse = (metric == 'throughput')
        ranked.sort(key=lambda x: x[1], reverse=reverse)

        return ranked


# Helper functions

def format_number(n: float) -> str:
    """Format number in human-readable form (1.2M, 3.4K, etc.)."""
    if n >= 1e9:
        return f"{n/1e9:.1f}B"
    elif n >= 1e6:
        return f"{n/1e6:.1f}M"
    elif n >= 1e3:
        return f"{n/1e3:.1f}K"
    else:
        return f"{n:.1f}"


def get_device() -> str:
    """Auto-detect best available device."""
    if torch.cuda.is_available():
        return 'cuda'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    else:
        return 'cpu'


def estimate_batch_memory(model: nn.Module, batch_size: int, input_size: Tuple[int, int, int, int]) -> float:
    """
    Rough estimate of memory usage for a given batch size.

    Args:
        model: PyTorch model
        batch_size: Batch size
        input_size: Single input shape (1, C, H, W)

    Returns:
        Estimated memory in MB
    """
    profiler = MemoryProfiler(model)

    # Model size
    model_info = profiler.measure_model_size()
    model_mb = model_info['total_size_mb']

    # Input size
    input_mb = (batch_size * input_size[1] * input_size[2] * input_size[3] * 4) / (1024 ** 2)

    # Activation size (rough estimate: scale linearly with batch)
    activation_info = profiler.measure_activation_memory(input_size)
    activation_mb = activation_info['total_activation_mb'] * batch_size

    total_mb = model_mb + input_mb + activation_mb
    return total_mb
