"""
CPU thread configuration module for optimizing PyTorch and OpenMP performance.

This module provides utilities to configure the number of threads used by PyTorch
and OpenMP for CPU-based inference, ensuring efficient utilization of all available
CPU cores.
"""

import os
import warnings
from typing import Optional

import torch


def configure_cpu_threads(num_threads: Optional[int] = None) -> None:
    """
    Configure PyTorch and OpenMP to use the specified number of CPU threads.
    
    This function optimizes CPU utilization for Whisper transcription by setting
    thread counts for PyTorch's intra-op parallelism and OpenMP. It should be called
    before loading models or performing inference for best results.
    
    Args:
        num_threads: Number of threads to use. If None, will:
                    1. Check WHISPER_NUM_THREADS environment variable
                    2. If not set, auto-detect physical CPU cores using psutil
                    3. If psutil unavailable, use PyTorch's default detection
    
    Environment Variables:
        WHISPER_NUM_THREADS: Override thread count (e.g., export WHISPER_NUM_THREADS=4)
    
    Example:
        >>> import whisper
        >>> from whisper.cpu_config import configure_cpu_threads
        >>> 
        >>> # Use all physical cores (auto-detect)
        >>> configure_cpu_threads()
        >>> 
        >>> # Explicitly set to 4 threads
        >>> configure_cpu_threads(4)
        >>> 
        >>> # Load model after configuration
        >>> model = whisper.load_model("tiny")
    
    Note:
        - Sets torch.set_num_threads() for intra-op parallelism
        - Sets torch.set_num_interop_threads(1) to avoid oversubscription
        - Sets OMP_NUM_THREADS environment variable for OpenMP
        - Sets MKL_NUM_THREADS environment variable for Intel MKL (if available)
        - Should be called once at startup, before model loading
    """
    # Check environment variable first
    if num_threads is None:
        env_threads = os.environ.get('WHISPER_NUM_THREADS')
        if env_threads is not None:
            try:
                num_threads = int(env_threads)
                print(f"[CPU Config] Using WHISPER_NUM_THREADS={num_threads}")
            except ValueError:
                warnings.warn(
                    f"Invalid WHISPER_NUM_THREADS value: {env_threads}. "
                    "Using auto-detection."
                )
    
    # Auto-detect physical cores if still not set
    if num_threads is None:
        try:
            import psutil
            num_threads = psutil.cpu_count(logical=False)
            if num_threads is None:
                # Fallback if psutil can't determine physical cores
                num_threads = psutil.cpu_count(logical=True)
                if num_threads is not None:
                    # Estimate physical cores as half of logical cores (for hyperthreading)
                    num_threads = max(1, num_threads // 2)
            print(f"[CPU Config] Auto-detected {num_threads} physical CPU cores")
        except ImportError:
            # psutil not available, use PyTorch's detection
            num_threads = torch.get_num_threads()
            print(
                f"[CPU Config] psutil not available, using PyTorch default "
                f"({num_threads} threads)"
            )
        except Exception as e:
            warnings.warn(f"Error detecting CPU cores: {e}. Using PyTorch default.")
            num_threads = torch.get_num_threads()
    
    # Ensure num_threads is at least 1
    num_threads = max(1, num_threads)
    
    # Configure PyTorch threading
    torch.set_num_threads(num_threads)
    torch.set_num_interop_threads(1)  # Avoid oversubscription
    
    # Configure OpenMP
    os.environ['OMP_NUM_THREADS'] = str(num_threads)
    
    # Configure Intel MKL if available
    # MKL is commonly used by PyTorch on Intel CPUs
    os.environ['MKL_NUM_THREADS'] = str(num_threads)
    
    # Print confirmation
    print(
        f"[CPU Config] Configured CPU threads: "
        f"PyTorch={torch.get_num_threads()}, "
        f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}, "
        f"MKL_NUM_THREADS={os.environ.get('MKL_NUM_THREADS')}"
    )


def get_current_thread_config() -> dict:
    """
    Get the current CPU thread configuration.
    
    Returns:
        Dictionary containing current thread settings:
        - torch_threads: PyTorch intra-op threads
        - torch_interop_threads: PyTorch inter-op threads
        - omp_threads: OpenMP threads (from environment)
        - mkl_threads: Intel MKL threads (from environment)
    """
    return {
        'torch_threads': torch.get_num_threads(),
        'torch_interop_threads': torch.get_num_interop_threads(),
        'omp_threads': os.environ.get('OMP_NUM_THREADS', 'not set'),
        'mkl_threads': os.environ.get('MKL_NUM_THREADS', 'not set'),
    }
