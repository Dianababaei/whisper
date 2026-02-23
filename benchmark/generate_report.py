"""
Benchmark execution script for measuring Whisper transcription performance.

This script orchestrates warmup runs, measurement runs, and metrics collection
to generate comprehensive JSON performance reports.

Usage:
    python benchmark/generate_report.py --model tiny --output-dir baseline --audio-file benchmark/audio_samples/benchmark_5min.npy
    python benchmark/generate_report.py --model base --output-dir candidate --audio-file path/to/audio.mp3
"""

import argparse
import json
import os
import sys
import traceback
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import whisper
from benchmark.config import SAMPLE_RATE
from benchmark.metrics import (
    calculate_statistics,
    calculate_throughput,
    get_peak_memory_mb,
    reset_gpu_memory_stats,
    time_gpu_operation,
)


def load_audio(audio_file: str) -> Tuple[np.ndarray, float]:
    """
    Load audio from either a .npy file or an audio file path.
    
    Args:
        audio_file: Path to audio file (.npy or audio format supported by ffmpeg)
    
    Returns:
        Tuple of (audio_array, audio_duration_sec)
    
    Raises:
        FileNotFoundError: If audio file doesn't exist
        RuntimeError: If audio loading fails
    """
    if not os.path.exists(audio_file):
        raise FileNotFoundError(f"Audio file not found: {audio_file}")
    
    # Check file extension
    if audio_file.endswith('.npy'):
        # Load from numpy file
        audio = np.load(audio_file)
        if not isinstance(audio, np.ndarray):
            raise RuntimeError(f"Expected numpy array, got {type(audio)}")
    else:
        # Load via whisper.load_audio()
        try:
            audio = whisper.load_audio(audio_file)
        except Exception as e:
            raise RuntimeError(f"Failed to load audio file {audio_file}: {e}")
    
    # Calculate duration
    audio_duration_sec = float(len(audio)) / SAMPLE_RATE
    
    return audio, audio_duration_sec


def measure_model_load_time(model_name: str) -> float:
    """
    Measure the time it takes to load a Whisper model.
    
    Args:
        model_name: Model name ('tiny', 'base', etc.)
    
    Returns:
        Model loading time in seconds
    
    Raises:
        RuntimeError: If model loading fails
    """
    def load_fn():
        whisper.load_model(model_name)
    
    try:
        elapsed = time_gpu_operation(load_fn)
        return elapsed
    except Exception as e:
        raise RuntimeError(f"Failed to measure model load time: {e}")


def warmup_phase(model: whisper.model.Whisper, audio: np.ndarray, warmup_runs: int) -> None:
    """
    Execute warmup runs to stabilize GPU state.
    
    Args:
        model: Loaded Whisper model
        audio: Audio array to transcribe
        warmup_runs: Number of warmup iterations
    """
    for i in range(warmup_runs):
        # Reset GPU memory before each warmup run
        reset_gpu_memory_stats()
        
        # Run transcription (discard results)
        try:
            _ = model.transcribe(audio, verbose=False)
        except Exception as e:
            print(f"Warning: Warmup run {i+1} failed: {e}")


def measurement_phase(
    model: whisper.model.Whisper,
    audio: np.ndarray,
    measurement_runs: int,
) -> Tuple[List[float], List[float], str]:
    """
    Execute measurement runs and collect metrics.
    
    Args:
        model: Loaded Whisper model
        audio: Audio array to transcribe
        measurement_runs: Number of measurement iterations
    
    Returns:
        Tuple of (latencies, memory_values, transcription_text)
        - latencies: List of transcription times (seconds)
        - memory_values: List of peak memory usage (MB)
        - transcription_text: Transcription from first iteration
    
    Raises:
        RuntimeError: If measurement runs fail
    """
    latencies = []
    memory_values = []
    transcription_text = ""
    first_result = None
    
    for iteration in range(measurement_runs):
        # Reset GPU memory before each measurement
        reset_gpu_memory_stats()
        
        # Time transcription with GPU synchronization
        def transcribe_fn():
            nonlocal first_result
            result = model.transcribe(audio, verbose=False)
            if iteration == 0:
                first_result = result
            return result
        
        try:
            elapsed = time_gpu_operation(transcribe_fn)
            latencies.append(elapsed)
            
            # Record peak GPU memory
            peak_memory = get_peak_memory_mb()
            memory_values.append(peak_memory)
        
        except Exception as e:
            raise RuntimeError(f"Measurement run {iteration+1} failed: {e}")
    
    # Extract transcription text from first measurement
    if first_result is not None:
        transcription_text = first_result.get('text', '')
    
    return latencies, memory_values, transcription_text


def generate_report(
    model_name: str,
    output_dir: str,
    audio_file: str,
    warmup_runs: int = 2,
    measurement_runs: int = 5,
) -> bool:
    """
    Execute benchmark and generate JSON report.
    
    Args:
        model_name: Model name ('tiny' or 'base')
        output_dir: Output directory ('baseline' or 'candidate')
        audio_file: Path to audio file (.npy or audio format)
        warmup_runs: Number of warmup iterations
        measurement_runs: Number of measurement iterations
    
    Returns:
        True if report generated successfully, False otherwise
    """
    try:
        # Validate model
        if model_name not in ['tiny', 'base']:
            print(f"Error: Invalid model '{model_name}'. Must be 'tiny' or 'base'.")
            return False
        
        # Check CUDA availability
        if not torch.cuda.is_available():
            print("Warning: CUDA not available. Benchmarking on CPU.")
        
        # Load audio
        print(f"Loading audio from {audio_file}...")
        audio, audio_duration_sec = load_audio(audio_file)
        print(f"  Audio duration: {audio_duration_sec:.2f} seconds")
        
        # Create output directory if needed
        output_path = os.path.join('benchmark', output_dir)
        os.makedirs(output_path, exist_ok=True)
        
        # Measure model loading time
        print(f"Measuring model load time for '{model_name}'...")
        model_load_time = measure_model_load_time(model_name)
        print(f"  Model load time: {model_load_time:.4f} seconds")
        
        # Load model for transcription benchmarking
        print(f"Loading '{model_name}' model for benchmarking...")
        model = whisper.load_model(model_name)
        
        # Get GPU info
        gpu_name = "CPU"
        vram_gb = 0
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name()
            total_memory = torch.cuda.get_device_properties(0).total_memory
            vram_gb = int(total_memory / (1024 ** 3))
        
        # Warmup phase
        print(f"Running {warmup_runs} warmup iterations...")
        warmup_phase(model, audio, warmup_runs)
        
        # Measurement phase
        print(f"Running {measurement_runs} measurement iterations...")
        latencies, memory_values, transcription_text = measurement_phase(
            model, audio, measurement_runs
        )
        
        # Calculate statistics
        mean_latency, stddev_latency = calculate_statistics(latencies)
        mean_latency_with_load = mean_latency + model_load_time
        peak_memory = max(memory_values)
        throughput = calculate_throughput(audio_duration_sec, mean_latency)
        
        # Build report
        report = {
            "model": model_name,
            "hardware": {
                "gpu": gpu_name,
                "vram_gb": vram_gb,
            },
            "audio_duration_sec": audio_duration_sec,
            "metrics": {
                "latency_inference_only_mean": round(mean_latency, 4),
                "latency_inference_only_stddev": round(stddev_latency, 4),
                "latency_with_model_load_mean": round(mean_latency_with_load, 4),
                "model_load_time": round(model_load_time, 4),
                "gpu_memory_peak_mb": int(peak_memory),
                "throughput": round(throughput, 2),
            },
            "correctness": {
                "transcription_text": transcription_text,
            },
            "iterations": [
                {
                    "iteration": i + 1,
                    "latency": round(latencies[i], 4),
                    "memory_mb": int(memory_values[i]),
                }
                for i in range(measurement_runs)
            ],
        }
        
        # Save report
        report_path = os.path.join(output_path, f"report_{model_name}.json")
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\nReport saved to {report_path}")
        print("\n" + "=" * 60)
        print("BENCHMARK RESULTS")
        print("=" * 60)
        print(f"Model: {model_name}")
        print(f"GPU: {gpu_name}")
        print(f"Audio Duration: {audio_duration_sec:.2f}s")
        print(f"Mean Latency (inference only): {mean_latency:.4f}s")
        print(f"StdDev Latency: {stddev_latency:.4f}s")
        print(f"Mean Latency (with model load): {mean_latency_with_load:.4f}s")
        print(f"Peak GPU Memory: {peak_memory:.0f} MB")
        print(f"Throughput: {throughput:.2f}x real-time")
        print("=" * 60)
        
        return True
    
    except KeyboardInterrupt:
        print("\nBenchmark interrupted by user.")
        return False
    
    except Exception as e:
        print(f"Error during benchmarking: {e}")
        traceback.print_exc()
        return False


def main():
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="Benchmark Whisper transcription performance and generate JSON reports",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Benchmark tiny model with baseline audio
  python benchmark/generate_report.py --model tiny --output-dir baseline --audio-file benchmark/audio_samples/benchmark_5min.npy
  
  # Benchmark base model with custom audio
  python benchmark/generate_report.py --model base --output-dir candidate --audio-file /path/to/audio.mp3
  
  # Custom measurement runs
  python benchmark/generate_report.py --model tiny --output-dir baseline --audio-file benchmark/audio_samples/benchmark_5min.npy --warmup-runs 3 --measurement-runs 10
        """
    )
    
    parser.add_argument(
        '--model',
        required=True,
        choices=['tiny', 'base'],
        help='Model to benchmark (tiny or base)',
    )
    
    parser.add_argument(
        '--output-dir',
        required=True,
        choices=['baseline', 'candidate'],
        help='Output directory for report (baseline or candidate)',
    )
    
    parser.add_argument(
        '--audio-file',
        required=True,
        help='Path to audio file (.npy or audio format)',
    )
    
    parser.add_argument(
        '--warmup-runs',
        type=int,
        default=2,
        help='Number of warmup iterations (default: 2)',
    )
    
    parser.add_argument(
        '--measurement-runs',
        type=int,
        default=5,
        help='Number of measurement iterations (default: 5)',
    )
    
    args = parser.parse_args()
    
    # Execute benchmark
    success = generate_report(
        model_name=args.model,
        output_dir=args.output_dir,
        audio_file=args.audio_file,
        warmup_runs=args.warmup_runs,
        measurement_runs=args.measurement_runs,
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
