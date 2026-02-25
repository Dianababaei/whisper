"""
CPU benchmark execution script for measuring Whisper transcription performance on CPU.

This script orchestrates warmup runs, measurement runs, and metrics collection
to generate comprehensive JSON performance reports using CPU metrics.

Usage:
    python -m benchmark_cpu.generate_report --output-dir baseline
    python -m benchmark_cpu.generate_report --output-dir candidate
"""

import argparse
import json
import os
import sys
import traceback
from typing import Dict, List, Tuple

import numpy as np
import psutil

import whisper
from benchmark.config import WARMUP_RUNS, MEASUREMENT_RUNS, MODELS, SAMPLE_RATE
from benchmark.prepare_audio import prepare_audio
from benchmark_cpu.metrics import (
    time_cpu_operation,
    measure_cpu_utilization,
    get_peak_memory_mb,
    get_cpu_info,
    calculate_statistics,
    calculate_throughput,
)


def warmup_phase(model: whisper.model.Whisper, audio: np.ndarray, warmup_runs: int) -> None:
    """
    Execute warmup runs to stabilize CPU state.
    
    Args:
        model: Loaded Whisper model
        audio: Audio array to transcribe
        warmup_runs: Number of warmup iterations
    """
    for i in range(warmup_runs):
        try:
            # Run transcription (discard results)
            _ = model.transcribe(audio, verbose=False)
        except Exception as e:
            print(f"Warning: Warmup run {i+1} failed: {e}")


def measurement_phase(
    model: whisper.model.Whisper,
    audio: np.ndarray,
    measurement_runs: int,
    process: psutil.Process,
) -> Tuple[List[float], List[float], List[float], str]:
    """
    Execute measurement runs and collect CPU metrics.
    
    Args:
        model: Loaded Whisper model
        audio: Audio array to transcribe
        measurement_runs: Number of measurement iterations
        process: psutil.Process object for CPU/memory monitoring
    
    Returns:
        Tuple of (latencies, cpu_utils, memory_values, transcription_text)
        - latencies: List of inference times (seconds)
        - cpu_utils: List of CPU utilization percentages
        - memory_values: List of peak memory usage (MB)
        - transcription_text: Transcription from first iteration
    
    Raises:
        RuntimeError: If measurement runs fail
    """
    latencies = []
    cpu_utils = []
    memory_values = []
    transcription_text = ""
    first_result = None
    
    for iteration in range(measurement_runs):
        # Time transcription using wall-clock timer
        def transcribe_fn():
            nonlocal first_result
            result = model.transcribe(audio, verbose=False)
            if iteration == 0:
                first_result = result
            return result
        
        try:
            # Measure elapsed time and CPU utilization
            with time_cpu_operation(None) as timer:
                transcribe_fn()
            
            elapsed = timer.get('elapsed', 0)
            latencies.append(elapsed)
            
            # Record CPU utilization percentage
            cpu_util = measure_cpu_utilization(process)
            cpu_utils.append(cpu_util)
            
            # Record current memory usage
            memory_mb = get_peak_memory_mb(process)
            memory_values.append(memory_mb)
        
        except Exception as e:
            raise RuntimeError(f"Measurement run {iteration+1} failed: {e}")
    
    # Extract transcription text from first measurement
    if first_result is not None:
        transcription_text = first_result.get('text', '')
    
    return latencies, cpu_utils, memory_values, transcription_text


def measure_model_load_time(model_name: str) -> float:
    """
    Measure the time it takes to load a Whisper model on CPU.
    
    Args:
        model_name: Model name ('tiny', 'base', etc.)
    
    Returns:
        Model loading time in seconds
    
    Raises:
        RuntimeError: If model loading fails
    """
    def load_fn():
        whisper.load_model(model_name, device='cpu')
    
    try:
        with time_cpu_operation(None) as timer:
            load_fn()
        return timer.get('elapsed', 0)
    except Exception as e:
        raise RuntimeError(f"Failed to measure model load time: {e}")


def generate_report(
    model_name: str,
    output_dir: str,
    warmup_runs: int = WARMUP_RUNS,
    measurement_runs: int = MEASUREMENT_RUNS,
) -> bool:
    """
    Execute CPU benchmark and generate JSON report.
    
    Args:
        model_name: Model name ('tiny' or 'base')
        output_dir: Output directory ('baseline' or 'candidate')
        warmup_runs: Number of warmup iterations
        measurement_runs: Number of measurement iterations
    
    Returns:
        True if report generated successfully, False otherwise
    """
    try:
        # Validate model
        if model_name not in MODELS:
            print(f"Error: Invalid model '{model_name}'. Must be one of {MODELS}.")
            return False
        
        # Validate output directory
        if output_dir not in ['baseline', 'candidate']:
            print(f"Error: Invalid output directory '{output_dir}'. Must be 'baseline' or 'candidate'.")
            return False
        
        # Force CPU mode
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        print("CPU mode forced (CUDA_VISIBLE_DEVICES='')")
        
        # Configure CPU threads for optimal performance
        # Explicitly set to 4 threads (the number of physical cores available)
        print("Configuring CPU threads for optimal performance...")
        try:
            from whisper.cpu_config import configure_cpu_threads
            configure_cpu_threads(4)
        except Exception as e:
            print(f"Warning: Failed to configure CPU threads: {e}")
        
        # Prepare audio if not already done
        print("Preparing 5-minute audio sample...")
        if not prepare_audio():
            print("Warning: Could not prepare audio, will attempt to use existing file")
        
        audio_file = os.path.join('benchmark', 'audio_samples', 'benchmark_5min.npy')
        if not os.path.exists(audio_file):
            print(f"Error: Audio file not found: {audio_file}")
            return False
        
        # Load audio
        print(f"Loading audio from {audio_file}...")
        audio = np.load(audio_file)
        audio_duration_sec = float(len(audio)) / SAMPLE_RATE
        print(f"  Audio duration: {audio_duration_sec:.2f} seconds")
        
        # Create output directory if needed
        output_path = os.path.join('benchmark_cpu', output_dir)
        os.makedirs(output_path, exist_ok=True)
        
        # Get current process for monitoring
        process = psutil.Process()
        
        # Get CPU info
        print("Collecting system CPU information...")
        cpu_info = get_cpu_info()
        print(f"  CPU Model: {cpu_info['cpu_model']}")
        print(f"  CPU Cores: {cpu_info['cpu_cores']}")
        print(f"  RAM: {cpu_info['ram_gb']:.1f} GB")
        
        # Measure model loading time
        print(f"Measuring model load time for '{model_name}'...")
        model_load_time = measure_model_load_time(model_name)
        print(f"  Model load time: {model_load_time:.4f} seconds")
        
        # Load model for transcription benchmarking (CPU mode)
        print(f"Loading '{model_name}' model on CPU...")
        model = whisper.load_model(model_name, device='cpu')
        
        # Warmup phase
        print(f"Running {warmup_runs} warmup iterations...")
        warmup_phase(model, audio, warmup_runs)
        
        # Measurement phase
        print(f"Running {measurement_runs} measurement iterations...")
        latencies, cpu_utils, memory_values, transcription_text = measurement_phase(
            model, audio, measurement_runs, process
        )
        
        # Calculate statistics
        mean_latency, stddev_latency = calculate_statistics(latencies)
        mean_latency_with_load = mean_latency + model_load_time
        mean_cpu_util, stddev_cpu_util = calculate_statistics(cpu_utils)
        peak_memory = max(memory_values)
        throughput = calculate_throughput(audio_duration_sec, mean_latency)
        
        # Get min and max latencies
        min_latency = min(latencies)
        max_latency = max(latencies)
        
        # Build report
        report = {
            "model": model_name,
            "hardware": {
                "cpu_model": cpu_info['cpu_model'],
                "cpu_cores": cpu_info['cpu_cores'],
                "ram_gb": round(cpu_info['ram_gb'], 1),
            },
            "audio_duration_sec": audio_duration_sec,
            "metrics": {
                "latency_inference_only_mean": round(mean_latency, 4),
                "latency_inference_only_stddev": round(stddev_latency, 4),
                "latency_inference_only_min": round(min_latency, 4),
                "latency_inference_only_max": round(max_latency, 4),
                "latency_with_model_load_mean": round(mean_latency_with_load, 4),
                "cpu_utilization_mean": round(mean_cpu_util, 2),
                "cpu_utilization_stddev": round(stddev_cpu_util, 2),
                "system_memory_peak_mb": int(peak_memory),
                "throughput": round(throughput, 2),
            },
            "correctness": {
                "transcription_text": transcription_text,
            },
            "measurements": [
                {
                    "latency": round(latencies[i], 4),
                    "cpu_utilization": round(cpu_utils[i], 2),
                    "memory_mb": int(memory_values[i]),
                }
                for i in range(measurement_runs)
            ],
        }
        
        # Save report
        report_path = os.path.join(output_path, "report_cpu.json")
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\nReport saved to {report_path}")
        print("\n" + "=" * 60)
        print("BENCHMARK RESULTS (CPU)")
        print("=" * 60)
        print(f"Model: {model_name}")
        print(f"CPU: {cpu_info['cpu_model']}")
        print(f"Cores: {cpu_info['cpu_cores']}")
        print(f"RAM: {cpu_info['ram_gb']:.1f} GB")
        print(f"Audio Duration: {audio_duration_sec:.2f}s")
        print(f"Mean Latency (inference only): {mean_latency:.4f}s")
        print(f"StdDev Latency: {stddev_latency:.4f}s")
        print(f"Min Latency: {min_latency:.4f}s")
        print(f"Max Latency: {max_latency:.4f}s")
        print(f"Mean Latency (with model load): {mean_latency_with_load:.4f}s")
        print(f"Mean CPU Utilization: {mean_cpu_util:.2f}%")
        print(f"Peak Memory: {peak_memory:.0f} MB")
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
        description="Benchmark Whisper transcription performance on CPU and generate JSON reports",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Benchmark tiny model with baseline
  python -m benchmark_cpu.generate_report --output-dir baseline --model tiny
  
  # Benchmark base model with candidate
  python -m benchmark_cpu.generate_report --output-dir candidate --model base
        """
    )
    
    parser.add_argument(
        '--output-dir',
        required=True,
        choices=['baseline', 'candidate'],
        help='Output directory for report (baseline or candidate)',
    )
    
    parser.add_argument(
        '--model',
        default='tiny',
        choices=MODELS,
        help=f'Model to benchmark (default: tiny, choices: {", ".join(MODELS)})',
    )
    
    parser.add_argument(
        '--warmup-runs',
        type=int,
        default=WARMUP_RUNS,
        help=f'Number of warmup iterations (default: {WARMUP_RUNS})',
    )
    
    parser.add_argument(
        '--measurement-runs',
        type=int,
        default=MEASUREMENT_RUNS,
        help=f'Number of measurement iterations (default: {MEASUREMENT_RUNS})',
    )
    
    args = parser.parse_args()
    
    # Execute benchmark
    success = generate_report(
        model_name=args.model,
        output_dir=args.output_dir,
        warmup_runs=args.warmup_runs,
        measurement_runs=args.measurement_runs,
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
