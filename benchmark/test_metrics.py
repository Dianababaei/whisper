"""
Demo and test script for benchmark metrics utilities.

This script demonstrates all metrics functions and verifies they work correctly.
Run with: python -m benchmark.test_metrics
"""

import time
import torch
import sys
from benchmark.metrics import (
    time_gpu_operation,
    reset_gpu_memory_stats,
    get_peak_memory_mb,
    calculate_wer,
    calculate_statistics,
    calculate_throughput,
)


def test_gpu_timing():
    """Test GPU timing with CUDA synchronization."""
    print("\n" + "=" * 60)
    print("TEST: GPU Timing with CUDA Synchronization")
    print("=" * 60)
    
    # Check if CUDA is available
    if not torch.cuda.is_available():
        print("CUDA not available. Skipping GPU timing test.")
        return
    
    # Define a simple GPU operation
    def gpu_operation():
        x = torch.randn(1000, 1000, device='cuda')
        y = x @ x  # matrix multiplication
        return y
    
    # Measure timing
    elapsed = time_gpu_operation(gpu_operation)
    print(f"✓ GPU operation completed in {elapsed:.6f} seconds")
    print(f"  Expected: ~0.001-0.1 seconds for 1000x1000 matrix multiply")
    assert elapsed > 0, "Elapsed time should be positive"
    print("✓ GPU timing test PASSED")


def test_gpu_memory():
    """Test GPU memory tracking."""
    print("\n" + "=" * 60)
    print("TEST: GPU Memory Tracking")
    print("=" * 60)
    
    if not torch.cuda.is_available():
        print("CUDA not available. Skipping GPU memory test.")
        return
    
    # Reset memory stats
    reset_gpu_memory_stats()
    print("✓ GPU memory stats reset")
    
    # Allocate some memory
    x = torch.randn(5000, 5000, device='cuda')
    
    # Get peak memory
    peak_mb = get_peak_memory_mb()
    print(f"✓ Peak memory allocated: {peak_mb:.2f} MB")
    print(f"  Expected: ~95-100 MB for 5000x5000 float32 tensor (~100 MB)")
    assert peak_mb > 0, "Peak memory should be positive"
    assert peak_mb < 500, "Peak memory should be reasonable (< 500 MB)"
    
    # Clean up
    del x
    torch.cuda.empty_cache()
    print("✓ GPU memory test PASSED")


def test_wer_identical():
    """Test WER calculation with identical texts."""
    print("\n" + "=" * 60)
    print("TEST: WER - Identical Texts")
    print("=" * 60)
    
    ref = "the quick brown fox jumps over the lazy dog"
    hyp = "the quick brown fox jumps over the lazy dog"
    
    wer = calculate_wer(ref, hyp)
    print(f"✓ WER for identical texts: {wer:.2f}%")
    assert wer == 0.0, f"Expected 0% WER for identical texts, got {wer}%"
    print("✓ WER identical test PASSED")


def test_wer_single_substitution():
    """Test WER calculation with single word substitution."""
    print("\n" + "=" * 60)
    print("TEST: WER - Single Substitution")
    print("=" * 60)
    
    ref = "the quick brown fox"
    hyp = "the quick brown dog"
    
    wer = calculate_wer(ref, hyp)
    print(f"✓ WER for one substitution (4 words): {wer:.2f}%")
    expected_wer = (1 / 4) * 100  # 25%
    assert abs(wer - expected_wer) < 0.01, f"Expected {expected_wer}% WER, got {wer}%"
    print("✓ WER substitution test PASSED")


def test_wer_insertion():
    """Test WER calculation with insertion."""
    print("\n" + "=" * 60)
    print("TEST: WER - Insertion")
    print("=" * 60)
    
    ref = "hello world"
    hyp = "hello beautiful world"
    
    wer = calculate_wer(ref, hyp)
    print(f"✓ WER with insertion (2 ref words): {wer:.2f}%")
    expected_wer = (1 / 2) * 100  # 50% (1 insertion)
    assert abs(wer - expected_wer) < 0.01, f"Expected {expected_wer}% WER, got {wer}%"
    print("✓ WER insertion test PASSED")


def test_wer_deletion():
    """Test WER calculation with deletion."""
    print("\n" + "=" * 60)
    print("TEST: WER - Deletion")
    print("=" * 60)
    
    ref = "hello beautiful world"
    hyp = "hello world"
    
    wer = calculate_wer(ref, hyp)
    print(f"✓ WER with deletion (3 ref words): {wer:.2f}%")
    expected_wer = (1 / 3) * 100  # ~33.33%
    assert abs(wer - expected_wer) < 0.01, f"Expected {expected_wer}% WER, got {wer}%"
    print("✓ WER deletion test PASSED")


def test_wer_case_insensitive():
    """Test WER calculation is case insensitive."""
    print("\n" + "=" * 60)
    print("TEST: WER - Case Insensitivity")
    print("=" * 60)
    
    ref = "The Quick Brown Fox"
    hyp = "the quick brown fox"
    
    wer = calculate_wer(ref, hyp)
    print(f"✓ WER with different cases: {wer:.2f}%")
    assert wer == 0.0, f"Expected 0% WER (case insensitive), got {wer}%"
    print("✓ WER case insensitivity test PASSED")


def test_wer_empty_hypothesis():
    """Test WER calculation with empty hypothesis."""
    print("\n" + "=" * 60)
    print("TEST: WER - Empty Hypothesis")
    print("=" * 60)
    
    ref = "hello world"
    hyp = ""
    
    wer = calculate_wer(ref, hyp)
    print(f"✓ WER with empty hypothesis (2 ref words): {wer:.2f}%")
    expected_wer = (2 / 2) * 100  # 100% (2 deletions)
    assert abs(wer - expected_wer) < 0.01, f"Expected {expected_wer}% WER, got {wer}%"
    print("✓ WER empty hypothesis test PASSED")


def test_wer_empty_reference_error():
    """Test WER raises error on empty reference."""
    print("\n" + "=" * 60)
    print("TEST: WER - Empty Reference (Error Case)")
    print("=" * 60)
    
    ref = ""
    hyp = "hello world"
    
    try:
        wer = calculate_wer(ref, hyp)
        assert False, "Should have raised ValueError for empty reference"
    except ValueError as e:
        print(f"✓ Correctly raised ValueError: {e}")
        print("✓ WER empty reference test PASSED")


def test_statistics_multiple():
    """Test statistics calculation with multiple measurements."""
    print("\n" + "=" * 60)
    print("TEST: Statistics - Multiple Measurements")
    print("=" * 60)
    
    measurements = [0.45, 0.48, 0.46, 0.47, 0.49]
    mean, stddev = calculate_statistics(measurements)
    
    print(f"✓ Measurements: {measurements}")
    print(f"✓ Mean: {mean:.4f}")
    print(f"✓ StdDev: {stddev:.4f}")
    
    expected_mean = sum(measurements) / len(measurements)
    assert abs(mean - expected_mean) < 0.0001, f"Mean mismatch"
    assert stddev > 0, "StdDev should be positive for varied measurements"
    print("✓ Statistics multiple test PASSED")


def test_statistics_single():
    """Test statistics calculation with single measurement."""
    print("\n" + "=" * 60)
    print("TEST: Statistics - Single Measurement")
    print("=" * 60)
    
    measurements = [1.5]
    mean, stddev = calculate_statistics(measurements)
    
    print(f"✓ Single measurement: {measurements}")
    print(f"✓ Mean: {mean:.4f}")
    print(f"✓ StdDev: {stddev:.4f}")
    
    assert mean == 1.5, f"Mean should be 1.5, got {mean}"
    assert stddev == 0.0, f"StdDev should be 0 for single measurement, got {stddev}"
    print("✓ Statistics single test PASSED")


def test_statistics_empty_error():
    """Test statistics raises error on empty list."""
    print("\n" + "=" * 60)
    print("TEST: Statistics - Empty List (Error Case)")
    print("=" * 60)
    
    try:
        mean, stddev = calculate_statistics([])
        assert False, "Should have raised ValueError for empty list"
    except ValueError as e:
        print(f"✓ Correctly raised ValueError: {e}")
        print("✓ Statistics empty list test PASSED")


def test_throughput_realtime():
    """Test throughput calculation for real-time processing."""
    print("\n" + "=" * 60)
    print("TEST: Throughput - Real-time Processing")
    print("=" * 60)
    
    # 300 seconds of audio, 300 seconds processing = 1x real-time
    throughput = calculate_throughput(audio_duration_sec=300, elapsed_time_sec=300)
    print(f"✓ 300s audio in 300s processing: {throughput:.2f}x")
    assert abs(throughput - 1.0) < 0.01, f"Expected 1.0x, got {throughput}x"
    print("✓ Throughput real-time test PASSED")


def test_throughput_faster():
    """Test throughput calculation for faster-than-real-time processing."""
    print("\n" + "=" * 60)
    print("TEST: Throughput - Faster-than-Real-time")
    print("=" * 60)
    
    # 300 seconds of audio, 15 seconds processing = 20x real-time
    throughput = calculate_throughput(audio_duration_sec=300, elapsed_time_sec=15)
    print(f"✓ 300s audio in 15s processing: {throughput:.2f}x")
    assert abs(throughput - 20.0) < 0.01, f"Expected 20.0x, got {throughput}x"
    print("✓ Throughput faster test PASSED")


def test_throughput_slower():
    """Test throughput calculation for slower-than-real-time processing."""
    print("\n" + "=" * 60)
    print("TEST: Throughput - Slower-than-Real-time")
    print("=" * 60)
    
    # 10 seconds of audio, 20 seconds processing = 0.5x real-time
    throughput = calculate_throughput(audio_duration_sec=10, elapsed_time_sec=20)
    print(f"✓ 10s audio in 20s processing: {throughput:.2f}x")
    assert abs(throughput - 0.5) < 0.01, f"Expected 0.5x, got {throughput}x"
    print("✓ Throughput slower test PASSED")


def test_throughput_zero_error():
    """Test throughput raises error on zero elapsed time."""
    print("\n" + "=" * 60)
    print("TEST: Throughput - Zero Elapsed Time (Error Case)")
    print("=" * 60)
    
    try:
        throughput = calculate_throughput(audio_duration_sec=300, elapsed_time_sec=0)
        assert False, "Should have raised ValueError for zero elapsed time"
    except ValueError as e:
        print(f"✓ Correctly raised ValueError: {e}")
        print("✓ Throughput zero error test PASSED")


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("BENCHMARK METRICS TEST SUITE")
    print("=" * 60)
    
    tests = [
        test_gpu_timing,
        test_gpu_memory,
        test_wer_identical,
        test_wer_single_substitution,
        test_wer_insertion,
        test_wer_deletion,
        test_wer_case_insensitive,
        test_wer_empty_hypothesis,
        test_wer_empty_reference_error,
        test_statistics_multiple,
        test_statistics_single,
        test_statistics_empty_error,
        test_throughput_realtime,
        test_throughput_faster,
        test_throughput_slower,
        test_throughput_zero_error,
    ]
    
    passed = 0
    failed = 0
    
    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"\n✗ TEST FAILED: {test_fn.__name__}")
            print(f"  Error: {e}")
            import traceback
            traceback.print_exc()
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    print(f"Passed: {passed}/{len(tests)}")
    print(f"Failed: {failed}/{len(tests)}")
    print("=" * 60)
    
    if failed > 0:
        sys.exit(1)
    else:
        print("\n✓ ALL TESTS PASSED!")
        sys.exit(0)


if __name__ == "__main__":
    main()
