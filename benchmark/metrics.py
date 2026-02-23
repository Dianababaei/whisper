"""
GPU performance metrics and correctness validation utilities for Whisper benchmarking.

This module provides utilities for:
- GPU-aware timing with CUDA synchronization
- GPU memory tracking
- Word Error Rate (WER) calculation
- Statistical analysis of measurements
"""

import time
import statistics
from typing import Callable, Tuple, List, Optional

import torch


# GPU Timing and Memory Functions

def time_gpu_operation(callable_fn: Callable) -> float:
    """
    Measure execution time of a GPU operation with proper CUDA synchronization.
    
    This function ensures accurate timing by synchronizing the GPU before and after
    execution, eliminating timing errors from asynchronous GPU operations.
    
    Args:
        callable_fn: A callable (function or lambda) that performs a GPU operation.
                    Should be a simple operation or return quickly after GPU work.
    
    Returns:
        float: Elapsed time in seconds (float).
    
    Raises:
        RuntimeError: If CUDA is not available (when torch.cuda is accessed).
    
    Example:
        >>> import torch
        >>> def gpu_operation():
        ...     x = torch.randn(1000, 1000).cuda()
        ...     y = x @ x  # matrix multiplication
        ...     return y
        >>> elapsed = time_gpu_operation(gpu_operation)
        >>> print(f"Operation took {elapsed:.4f} seconds")
    """
    torch.cuda.synchronize()
    start_time = time.perf_counter()
    callable_fn()
    torch.cuda.synchronize()
    elapsed_time = time.perf_counter() - start_time
    return elapsed_time


def reset_gpu_memory_stats() -> None:
    """
    Reset GPU memory statistics for accurate peak memory measurement.
    
    Resets the peak memory counter to zero, allowing measurement of peak memory
    usage for the next operation. Must be called before timing operations where
    peak memory is measured.
    
    Raises:
        RuntimeError: If CUDA is not available.
    
    Example:
        >>> reset_gpu_memory_stats()
        >>> # ... perform GPU operation ...
        >>> peak_mb = get_peak_memory_mb()
    """
    torch.cuda.reset_peak_memory_stats()


def get_peak_memory_mb() -> float:
    """
    Get the peak GPU memory allocated since the last reset.
    
    Returns:
        float: Peak memory usage in megabytes (MB).
    
    Raises:
        RuntimeError: If CUDA is not available.
    
    Example:
        >>> reset_gpu_memory_stats()
        >>> x = torch.randn(10000, 10000).cuda()
        >>> peak_mb = get_peak_memory_mb()
        >>> print(f"Peak memory: {peak_mb:.2f} MB")
    
    Note:
        Typical values for Whisper models:
        - tiny: ~100-150 MB
        - base: ~200-400 MB
    """
    peak_memory_bytes = torch.cuda.max_memory_allocated()
    peak_memory_mb = peak_memory_bytes / (1024 ** 2)
    return peak_memory_mb


# Word Error Rate Calculation

def _levenshtein_distance(s1: List[str], s2: List[str]) -> Tuple[int, int, int, int]:
    """
    Compute Levenshtein distance between two sequences of words.
    
    Uses dynamic programming to calculate edit distance and tracks the individual
    operations (insertions, deletions, substitutions) required to transform s1 to s2.
    
    Args:
        s1: First sequence of words.
        s2: Second sequence of words.
    
    Returns:
        tuple: (substitutions, insertions, deletions, distance)
            - substitutions: Number of word substitutions
            - insertions: Number of word insertions
            - deletions: Number of word deletions
            - distance: Total edit distance
    """
    if len(s1) == 0:
        return 0, len(s2), 0, len(s2)
    if len(s2) == 0:
        return 0, 0, len(s1), len(s1)
    
    # Create DP table
    rows = len(s1) + 1
    cols = len(s2) + 1
    dp = [[0] * cols for _ in range(rows)]
    
    # Initialize first row and column
    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j
    
    # Fill DP table
    for i in range(1, rows):
        for j in range(1, cols):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j - 1],  # substitution
                    dp[i - 1][j],      # deletion
                    dp[i][j - 1]       # insertion
                )
    
    # Backtrack to count operations
    substitutions = 0
    insertions = 0
    deletions = 0
    i, j = len(s1), len(s2)
    
    while i > 0 or j > 0:
        if i > 0 and j > 0 and s1[i - 1] == s2[j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i - 1][j - 1] == dp[i][j] - 1:
            substitutions += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i - 1][j] == dp[i][j] - 1:
            deletions += 1
            i -= 1
        elif j > 0 and dp[i][j - 1] == dp[i][j] - 1:
            insertions += 1
            j -= 1
    
    distance = dp[len(s1)][len(s2)]
    return substitutions, insertions, deletions, distance


def calculate_wer(reference_text: str, hypothesis_text: str) -> float:
    """
    Calculate Word Error Rate (WER) between reference and hypothesis texts.
    
    WER is a common metric for evaluating speech recognition accuracy. It measures
    the percentage of words that differ between the reference (ground truth) and
    hypothesis (model output) texts.
    
    Formula:
        WER = (insertions + deletions + substitutions) / num_reference_words * 100
    
    Args:
        reference_text: Ground truth text (expected output).
        hypothesis_text: Model output text to evaluate.
    
    Returns:
        float: Word Error Rate as a percentage (0-100+).
                - 0% means texts are identical
                - >100% indicates more errors than reference words (many insertions)
    
    Raises:
        ValueError: If reference text is empty (cannot calculate WER with no reference).
    
    Example:
        >>> ref = "the quick brown fox"
        >>> hyp = "the quick brown dog"
        >>> wer = calculate_wer(ref, hyp)
        >>> print(f"WER: {wer:.2f}%")  # Output: WER: 25.00%
        
        >>> # Identical texts
        >>> wer = calculate_wer("hello world", "hello world")
        >>> print(f"WER: {wer:.2f}%")  # Output: WER: 0.00%
    
    Note:
        Text normalization:
        - Converts to lowercase
        - Splits by whitespace
        - Strips leading/trailing whitespace
    """
    # Normalize texts: lowercase and strip whitespace
    ref_normalized = reference_text.lower().strip()
    hyp_normalized = hypothesis_text.lower().strip()
    
    # Split into words
    ref_words = ref_normalized.split()
    hyp_words = hyp_normalized.split()
    
    # Handle empty reference
    if len(ref_words) == 0:
        raise ValueError("Reference text cannot be empty")
    
    # Calculate Levenshtein distance and operations
    substitutions, insertions, deletions, _ = _levenshtein_distance(
        ref_words, hyp_words
    )
    
    # Calculate WER
    total_errors = substitutions + insertions + deletions
    wer = (total_errors / len(ref_words)) * 100
    
    return wer


# Statistical Helpers

def calculate_statistics(measurements: List[float]) -> Tuple[float, float]:
    """
    Calculate mean and standard deviation of measurements.
    
    Args:
        measurements: List of numerical measurements (e.g., execution times).
    
    Returns:
        tuple: (mean, stddev)
            - mean: Arithmetic mean of measurements
            - stddev: Sample standard deviation (uses N-1 denominator)
    
    Raises:
        ValueError: If measurements list is empty.
        StatisticsError: If trying to compute stddev with only 1 measurement
                        (standard deviation undefined for single sample).
    
    Example:
        >>> times = [0.45, 0.48, 0.46, 0.47, 0.49]
        >>> mean, stddev = calculate_statistics(times)
        >>> print(f"Mean: {mean:.4f}s, StdDev: {stddev:.4f}s")
        
        >>> # Single measurement (mean works, stddev raises error)
        >>> mean, _ = calculate_statistics([1.5])
        >>> print(f"Mean: {mean}")
    
    Note:
        - Uses statistics.stdev() which calculates sample standard deviation (N-1)
        - For single measurement, will raise statistics.StatisticsError on stddev
        - For two measurements, stddev can be calculated (Bessel's correction)
    """
    if not measurements:
        raise ValueError("Measurements list cannot be empty")
    
    mean = statistics.mean(measurements)
    
    # For single measurement, stddev is undefined
    if len(measurements) == 1:
        stddev = 0.0  # or raise, depending on preference
    else:
        stddev = statistics.stdev(measurements)
    
    return mean, stddev


def calculate_throughput(audio_duration_sec: float, elapsed_time_sec: float) -> float:
    """
    Calculate throughput (audio processing speed ratio).
    
    Throughput is the ratio of audio duration to actual processing time.
    Values > 1.0 indicate real-time or faster-than-real-time processing.
    
    Formula:
        throughput = audio_duration / elapsed_time
    
    Args:
        audio_duration_sec: Duration of audio processed, in seconds.
        elapsed_time_sec: Actual processing time, in seconds.
    
    Returns:
        float: Throughput ratio.
            - 1.0 means real-time processing (1 sec audio = 1 sec processing)
            - 2.0 means 2x real-time (1 sec audio = 0.5 sec processing)
            - 0.5 means 0.5x real-time (1 sec audio = 2 sec processing)
    
    Raises:
        ValueError: If elapsed_time_sec is zero or negative.
        ValueError: If audio_duration_sec is negative.
    
    Example:
        >>> # Processing 300 seconds of audio in 15 seconds
        >>> throughput = calculate_throughput(audio_duration_sec=300, elapsed_time_sec=15)
        >>> print(f"Throughput: {throughput:.2f}x real-time")  # Output: 20.00x
        
        >>> # Processing 10 seconds of audio in 20 seconds
        >>> throughput = calculate_throughput(10, 20)
        >>> print(f"Throughput: {throughput:.2f}x")  # Output: 0.50x
    """
    if elapsed_time_sec <= 0:
        raise ValueError("elapsed_time_sec must be positive")
    if audio_duration_sec < 0:
        raise ValueError("audio_duration_sec cannot be negative")
    
    throughput = audio_duration_sec / elapsed_time_sec
    return throughput
