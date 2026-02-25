"""
CPU performance metrics and resource monitoring utilities for CPU-based benchmarking.

This module provides utilities for:
- CPU-aware timing with perf_counter()
- CPU utilization monitoring
- Memory tracking (RSS-based)
- System hardware information collection
- Re-exports of common statistical functions from benchmark.metrics
"""

import time
import platform
from contextlib import contextmanager
from typing import List, Tuple, Dict, Optional

import psutil

# Import and re-export functions from benchmark.metrics
from benchmark.metrics import (
    calculate_wer,
    calculate_statistics,
    calculate_throughput,
)

__all__ = [
    "time_cpu_operation",
    "measure_cpu_utilization",
    "get_peak_memory_mb",
    "track_peak_memory",
    "get_cpu_info",
    "calculate_wer",
    "calculate_statistics",
    "calculate_throughput",
]


# CPU Timing Functions

@contextmanager
def time_cpu_operation(operation_func):
    """
    Context manager to measure CPU operation execution time with wall-clock timing.
    
    Uses time.perf_counter() for high-resolution timing without CUDA dependencies.
    Can be used with 'with' statement to measure code blocks.
    
    Measures both:
    - Inference-only latency (when used with just the inference call)
    - Latency including model load time (when model loading is included in the with block)
    
    Args:
        operation_func: Not used in context manager form, kept for interface compatibility.
                       The actual operation should be in the with block.
    
    Yields:
        dict: Dictionary with 'start' timestamp (seconds from perf_counter)
    
    Example:
        >>> def model_inference():
        ...     # simulate inference
        ...     time.sleep(0.1)
        ...
        >>> with time_cpu_operation(None) as timer:
        ...     model_inference()
        >>> elapsed = timer.get('elapsed', 0)
        >>> print(f"Inference took {elapsed:.4f} seconds")
    
    Note:
        - Does not require CUDA or GPU
        - Uses high-resolution timer (time.perf_counter)
        - Can measure model loading + inference by including loading in with block
    """
    start_time = time.perf_counter()
    timer_dict = {'start': start_time}
    try:
        yield timer_dict
    finally:
        elapsed_time = time.perf_counter() - start_time
        timer_dict['elapsed'] = elapsed_time


# CPU Utilization Functions

def measure_cpu_utilization(process: psutil.Process) -> float:
    """
    Measure average CPU utilization as a percentage across all cores.
    
    Returns the CPU percent utilized by the process, normalized to 0-100%.
    The measurement represents CPU usage during the interval since last call
    to cpu_percent() for this process.
    
    Args:
        process: A psutil.Process object for the target process.
    
    Returns:
        float: CPU utilization percentage (0-100%).
               - 0.0 means no CPU usage
               - 100.0 means full utilization of one core
               - >100.0 means multiple cores are being used
    
    Example:
        >>> import psutil
        >>> proc = psutil.Process()  # current process
        >>> cpu_util = measure_cpu_utilization(proc)
        >>> print(f"CPU usage: {cpu_util:.1f}%")
    
    Note:
        - The first call to cpu_percent() will return 0.0
        - Subsequent calls measure usage since the previous call
        - For meaningful results, call this during or shortly after operation
    """
    cpu_percent = process.cpu_percent(interval=0.1)
    return cpu_percent


# Memory Tracking Functions

def get_peak_memory_mb(process: psutil.Process) -> float:
    """
    Get current RSS (Resident Set Size) memory usage of a process in megabytes.
    
    RSS represents the physical memory currently allocated to the process.
    This is a snapshot of current memory, not peak memory.
    
    Args:
        process: A psutil.Process object for the target process.
    
    Returns:
        float: Current memory usage in megabytes (MB).
    
    Example:
        >>> import psutil
        >>> proc = psutil.Process()
        >>> mem_mb = get_peak_memory_mb(proc)
        >>> print(f"Memory usage: {mem_mb:.2f} MB")
    
    Note:
        - Typical values for Whisper models:
          * tiny: ~100-150 MB
          * base: ~200-400 MB
        - This is current usage, not peak. Use track_peak_memory() for peak tracking.
    """
    memory_bytes = process.memory_info().rss
    memory_mb = memory_bytes / (1024 * 1024)
    return memory_mb


def track_peak_memory(measurements: List[float]) -> float:
    """
    Track and return the maximum memory usage across all measurement iterations.
    
    Args:
        measurements: List of memory measurements in MB (floats).
    
    Returns:
        float: Peak (maximum) memory usage in MB across all measurements.
    
    Raises:
        ValueError: If measurements list is empty.
    
    Example:
        >>> # Collect memory measurements during multiple inference iterations
        >>> import psutil
        >>> measurements = []
        >>> proc = psutil.Process()
        >>> for _ in range(5):
        ...     mem = get_peak_memory_mb(proc)
        ...     measurements.append(mem)
        ...     # Do inference work
        ...
        >>> peak_mem = track_peak_memory(measurements)
        >>> print(f"Peak memory: {peak_mem:.2f} MB")
    
    Note:
        - Call get_peak_memory_mb() in a loop and collect results
        - Then pass all measurements to this function
    """
    if not measurements:
        raise ValueError("Measurements list cannot be empty")
    
    return max(measurements)


# System Information Functions

def get_cpu_info() -> Dict[str, any]:
    """
    Collect and return system CPU and memory information.
    
    Returns hardware details useful for benchmarking context and reporting.
    
    Returns:
        dict: Dictionary with keys:
            - 'cpu_model' (str): CPU model name from platform.processor()
            - 'cpu_cores' (int): Number of physical cores (not logical/hyperthreaded)
            - 'ram_gb' (float): Total system RAM in gigabytes
    
    Example:
        >>> info = get_cpu_info()
        >>> print(f"CPU: {info['cpu_model']}")
        >>> print(f"Cores: {info['cpu_cores']}")
        >>> print(f"RAM: {info['ram_gb']:.1f} GB")
        >>> # Output example:
        >>> # CPU: Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz
        >>> # Cores: 8
        >>> # RAM: 32.0 GB
    
    Note:
        - cpu_cores uses logical=False to get physical core count (no hyperthreading)
        - ram_gb is calculated from total system memory, not available memory
    """
    cpu_model = platform.processor()
    cpu_cores = psutil.cpu_count(logical=False)
    ram_bytes = psutil.virtual_memory().total
    ram_gb = ram_bytes / (1024 ** 3)
    
    return {
        'cpu_model': cpu_model,
        'cpu_cores': cpu_cores,
        'ram_gb': ram_gb,
    }
