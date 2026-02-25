# Whisper CPU Transcription Benchmark Suite

A comprehensive benchmarking framework for measuring and comparing Whisper transcription performance on CPU hardware. This suite enables developers to evaluate optimization changes through controlled performance testing and statistical analysis.

## Overview and Purpose

The Whisper CPU Transcription Benchmark Suite provides a structured workflow for:

- **Measuring baseline performance** of Whisper models on target CPU hardware
- **Quantifying optimization impact** after code changes
- **Ensuring transcription correctness** through Word Error Rate (WER) validation
- **Detecting statistically significant improvements** using rigorous statistical methods
- **Tracking CPU utilization, latency, and memory metrics** for inference workloads

### CPU vs GPU Benchmarking

This suite focuses on **CPU-based transcription**, complementing the GPU benchmark suite:

| Aspect | CPU Benchmark | GPU Benchmark |
|--------|---------------|---------------|
| **Target Hardware** | Core i7 CPU, 16GB+ RAM | NVIDIA RTX 3050, 4GB VRAM |
| **GPU Required** | No | Yes (NVIDIA with CUDA) |
| **Key Metrics** | CPU utilization, latency, peak memory | GPU memory, latency, throughput |
| **Use Cases** | Server deployments, edge inference, CPU-only environments | Real-time transcription, batch processing on GPU clusters |
| **Model Targets** | tiny, base | tiny, base |
| **Model Load Time** | Usually fast (<1s) | Slow (2-3s) due to GPU transfer |

### Target Hardware

- **CPU**: Intel Core i7 (or equivalent AMD/ARM processor)
- **System RAM**: 16GB or higher
- **GPU**: Not required (CPU-only)
- **Audio Sample**: 5-minute mono audio at 16kHz (~16MB)

### Supported Models

- `tiny` - Fast, lightweight model (~40M parameters)
- `base` - Balanced performance/accuracy model (~80M parameters)

## Hardware Requirements

### Minimum vs Recommended Specifications

| Component | Minimum | Recommended |
|-----------|---------|------------|
| CPU | 4 cores @ 2GHz | Core i7/i9 or equivalent (8+ cores @ 3GHz+) |
| System RAM | 8GB | 16GB+ |
| Storage | 2GB free | 5GB free (for model caching) |
| Python | 3.8+ | 3.10+ |
| OS | Linux, macOS, Windows | Linux (Ubuntu 20.04+) |

### Hardware Rationale

- **Core i7 (or equivalent)**: Provides sufficient computational power for real-time transcription. Modern i7 processors with 6-10 cores at 3.5-4.5GHz can achieve 10-50x real-time throughput depending on model.
- **16GB+ RAM**: Necessary headroom for model loading (~200-500MB) plus system memory for audio processing and buffer allocation. Prevents memory thrashing.
- **No GPU required**: CPU-only deployment is ideal for cost-sensitive environments, edge devices, or systems where GPU is unavailable or expensive.

## Software Requirements

### Python Packages

The benchmark suite requires these Python packages:

```
torch>=2.0.0          # PyTorch (CPU version sufficient)
numpy>=1.21.0         # Numerical computing
psutil>=5.9.0         # CPU/memory monitoring
openai-whisper>=20230314  # Whisper ASR model
```

### Installation

**Install with the Whisper project**:

```bash
pip install -e ".[dev]"
```

This installs all required dependencies including `psutil` and development tools.

**Or manually install dependencies**:

```bash
# Install PyTorch (CPU version)
pip install torch torchvision torchaudio

# Install other dependencies
pip install numpy psutil openai-whisper
```

### Verify Installation

Test that everything is installed correctly:

```bash
python -c "import torch, psutil, whisper; print('All packages installed successfully')"
```

Expected output:
```
All packages installed successfully
```

## Complete Usage Workflow

The CPU benchmark suite follows a **5-step process** to measure optimization impact:

### Step 1: Prepare Audio Sample (One-Time Setup)

Generate the reproducible 5-minute benchmark audio:

```bash
python benchmark/prepare_audio.py
```

**Expected output**:
```
Audio duration: 300.00 seconds
Target duration: 300 seconds
Tolerance: ±1.0 seconds
Verification: PASS
File size: 16.00 MB
```

**What it does**:
- Loads reference audio from `tests/jfk.flac`
- Concatenates it to create exactly 5 minutes of audio
- Saves as `benchmark/audio_samples/benchmark_5min.npy`
- Reusable for all subsequent benchmarks

**Note**: This step is required only once. The audio sample is then reused for all baseline and candidate benchmarks.

### Step 2: Generate Baseline Benchmark

Establish baseline performance metrics with the unmodified code:

```bash
# Benchmark tiny model
python -m benchmark_cpu.generate_report \
  --model tiny \
  --output-dir baseline

# Benchmark base model
python -m benchmark_cpu.generate_report \
  --model base \
  --output-dir baseline
```

**Expected output**:
```
Preparing 5-minute audio sample...
Loading audio from benchmark/audio_samples/benchmark_5min.npy...
  Audio duration: 300.00 seconds
Collecting system CPU information...
  CPU Model: Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz
  CPU Cores: 8
  RAM: 32.0 GB
Measuring model load time for 'tiny'...
  Model load time: 0.3421 seconds
Loading 'tiny' model on CPU...
Running 2 warmup iterations...
Running 5 measurement iterations...

============================================================
BENCHMARK RESULTS (CPU)
============================================================
Model: tiny
CPU: Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz
Cores: 8
RAM: 32.0 GB
Audio Duration: 300.00s
Mean Latency (inference only): 45.2341s
StdDev Latency: 0.8432s
Min Latency: 44.5123s
Max Latency: 46.2912s
Mean Latency (with model load): 45.5762s
Mean CPU Utilization: 45.32%
Peak Memory: 286 MB
Throughput: 6.63x real-time
============================================================

Report saved to benchmark_cpu/baseline/report_cpu.json
```

**Duration**: ~2 minutes per model (tiny ~2min, base ~4min)

**Generated files**:
- `benchmark_cpu/baseline/report_cpu.json` - Tiny model baseline metrics
- `benchmark_cpu/baseline/report_cpu.json` - Base model baseline metrics (if run separately)

### Step 3: Make Code Optimizations

Implement your optimizations to the Whisper codebase:

```bash
# Edit source code using your preferred editor
nano whisper/model.py
# or
vim whisper/decoder.py
```

Typical optimization areas for CPU:
- **Kernel optimizations**: Use more efficient matrix operations
- **Memory access patterns**: Improve cache locality
- **Quantization**: Reduce model precision if acceptable
- **Batch processing**: Process multiple audio chunks efficiently
- **Multithreading**: Utilize multiple CPU cores effectively

### Step 4: Generate Candidate Benchmark

Measure performance with your optimizations:

```bash
# Benchmark tiny model with changes
python -m benchmark_cpu.generate_report \
  --model tiny \
  --output-dir candidate

# Benchmark base model with changes
python -m benchmark_cpu.generate_report \
  --model base \
  --output-dir candidate
```

**Same output format as Step 2**, but with updated metrics reflecting your changes.

### Step 5: Compare Results

Analyze the performance impact of your changes:

```bash
# Compare tiny model
python benchmark_cpu/compare.py \
  --baseline benchmark_cpu/baseline/report_cpu.json \
  --candidate benchmark_cpu/candidate/report_cpu.json

# Compare base model
python benchmark_cpu/compare.py \
  --baseline benchmark_cpu/baseline/report_cpu.json \
  --candidate benchmark_cpu/candidate/report_cpu.json
```

**Expected output for improvement**:
```
CPU Benchmark Comparison
==========================================================================================
Baseline: Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz, 8 cores, 32.0GB RAM
Candidate: Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz, 8 cores, 32.0GB RAM

Metric                         Baseline        Candidate       Improvement    Significant?   
------------------------------------------------------------------------------------------
Inference Latency (s)          45.2±0.8        42.8            -5.3%          YES ✓          
Latency w/ Load (s)            45.6±0.8        43.1            -5.5%          YES ✓          
CPU Utilization (%)            45.3±2.1        48.7            +7.5%          YES ✓          
Peak Memory (MB)               286.0           268.0           -6.3%          YES ✓          
Throughput (RTF)               6.6             7.0             +6.1%          YES ✓          

WER: 0.00 (baseline) vs 0.00 (candidate) - PASS ✓

Overall: PASS ✓ - Significant improvements detected with no accuracy regression
```

## Metrics Interpretation Guide

### Inference Latency Metrics

#### latency_inference_only_mean / latency_inference_only_stddev

**Definition**: Wall-clock seconds to transcribe the 5-minute audio, excluding model loading

**Unit**: Seconds (s)

**Direction**: Lower is better (negative improvement % = faster)

**What it measures**:
- Pure transcription speed without model loading overhead
- Important for repeated transcription scenarios
- Reflects optimization impact on inference code path

**Typical values**:
| Model | CPU (8-core i7 @ 3.5GHz) | Expected Range |
|-------|--------------------------|-----------------|
| tiny | 40-50s | 35-55s |
| base | 90-110s | 80-130s |

**Example**:
```
Baseline: 45.23s ± 0.84s
Candidate: 42.84s ± 0.78s
Improvement: -5.3% (faster)
Interpretation: 3-second reduction in processing time
```

#### latency_with_model_load_mean

**Definition**: Total time including model loading from disk to memory

**Unit**: Seconds (s)

**Direction**: Lower is better

**What it measures**:
- Real-world cold-start latency
- Includes one-time model loading cost
- Important for first-invocation performance

**Example**:
```
Baseline: 45.58s (includes 0.34s model load)
Candidate: 43.18s (includes 0.34s model load)
Improvement: -5.3%
Interpretation: Model loading time unchanged, inference improved
```

### CPU Utilization Metric

#### cpu_utilization_mean / cpu_utilization_stddev

**Definition**: Average CPU utilization percentage during transcription

**Unit**: Percentage (0-100% per core, can exceed 100% for multi-core)

**Direction**: Higher is better (more efficient use of available cores)

**Interpretation**:
- `0%` = No CPU usage (unlikely)
- `50%` = Using one core fully on 2-core system, or 50% of one core on multi-core
- `100%` = One core fully utilized
- `200%` = Two cores fully utilized (on 4+ core system)
- `400%+` = Multiple cores heavily utilized (good for parallelizable workloads)

**Example**:
```
Baseline CPU: 45.3% ± 2.1%
Candidate CPU: 48.7% ± 1.8%
Improvement: +7.5% more CPU utilization
Interpretation: Code changes allow better core utilization, slight overhead but acceptable
```

**Note**: For CPU workloads, higher utilization often indicates better parallelization without proportional latency increase.

### Memory Metric

#### system_memory_peak_mb

**Definition**: Peak resident set size (RSS) memory used during transcription

**Unit**: Megabytes (MB)

**Direction**: Lower is better (less memory = more scalable)

**Interpretation**:
- Maximum memory allocated to the process during benchmark
- Includes model weights, intermediate activations, and buffers
- Determines system capability for scaling to multiple concurrent transcriptions

**Typical values**:
| Model | tiny | base |
|-------|------|------|
| Peak Memory | 150-250 MB | 300-500 MB |

**Example**:
```
Baseline: 286 MB
Candidate: 268 MB
Improvement: -6.3% (18 MB saved)
Interpretation: Optimizations reduced intermediate activation memory
```

**Practical implications**:
- tiny (268 MB): Can run 50+ concurrent instances on 16GB system
- base (450 MB): Can run 30+ concurrent instances on 16GB system

### Throughput Metric

#### throughput

**Definition**: Audio duration divided by processing time (real-time factor)

**Unit**: Multiple of real-time (x RTF)

**Direction**: Higher is better (faster than real-time)

**Interpretation**:
- `1.0x` = Real-time (1 second of audio = 1 second to process)
- `2.0x` = 2x real-time (1 second of audio = 0.5 seconds to process)
- `6.6x` = 6.6x real-time (300 seconds of audio = 45 seconds to process)

**Example**:
```
Baseline: 6.63x real-time
  → 300 seconds of audio processed in 45.2 seconds
  → Effective speed: ~6x faster than audio playback

Candidate: 7.02x real-time
  → 300 seconds of audio processed in 42.8 seconds
  → Improvement: +5.9%
```

### Correctness Metric

#### Word Error Rate (WER)

**Definition**: Percentage of words that differ between reference and hypothesis transcripts

**Unit**: Percentage (%)

**Direction**: Lower is better (fewer errors = better accuracy)

**Formula**:
```
WER = (Substitutions + Insertions + Deletions) / Reference_Words × 100
```

**Interpretation**:
- `0%` = Perfect match between baseline and candidate transcription
- `<0.5%` = Excellent, imperceptible differences
- `0.5-2%` = Good, minor differences
- `>2%` = Significant quality degradation

**Example**:
```
Reference text: "the quick brown fox jumps over the lazy dog" (8 words)
Hypothesis text: "the quick brown dog jumps over the lazy dog" (8 words)
Substitutions: 1 (fox → dog)
WER = (1 / 8) × 100 = 12.5%
```

**Default threshold**: 1.0% (candidate WER must not exceed baseline WER by more than 1.0%)

## Understanding Statistical Significance

The benchmark suite uses the **2-sigma rule** to determine statistical significance:

```
Significant if: |improvement_percentage| > 2 × baseline_stddev
```

### Why Statistical Significance Matters

When running repeated measurements, natural CPU variability occurs. The 2-sigma rule ensures improvements are real, not just measurement noise.

### Example Interpretation

**Scenario**: Baseline latency = 45.23s ± 0.84s (stddev)

Significance threshold: 2 × 0.84 = 1.68%

**Candidate results**:

| Improvement | Significant? | Explanation |
|------------|-------------|------------|
| +0.5% | NO | Below 1.68% threshold; could be measurement noise |
| +1.8% | YES | Above threshold; likely real improvement |
| +5.3% | YES | Well above threshold; substantial improvement |
| -2.3% | YES | Negative direction, above threshold; real regression |

### Reading Comparison Output

Look for the "YES ✓" marker in the "Significant?" column:

```
Inference Latency (s)          45.2±0.8        42.8            -5.3%          YES ✓
CPU Utilization (%)            45.3±2.1        48.7            +7.5%          YES ✓
Peak Memory (MB)               286.0           268.0           -6.3%          YES ✓
Throughput (RTF)               6.6             7.0             +6.1%          YES ✓
```

**Pass/Fail Logic**:
- **PASS**: Significant improvements AND WER didn't degrade
- **FAIL**: Significant regressions OR WER degraded
- **INFO**: No significant changes detected

## Directory Structure

```
benchmark_cpu/
├── README.md                          # This file
├── __init__.py                        # Python module marker
├── generate_report.py                 # Benchmark execution script
├── compare.py                         # Comparison analysis script
├── metrics.py                         # CPU metrics utilities
├── audio_samples/                     # (shared from benchmark/)
│   └── benchmark_5min.npy            # 5-minute benchmark audio (shared)
├── baseline/                          # Baseline benchmark results
│   └── report_cpu.json               # Baseline metrics JSON
└── candidate/                         # Candidate benchmark results
    └── report_cpu.json               # Candidate metrics JSON
```

### Code Sharing Strategy

The benchmark_cpu suite **reuses components** from `benchmark/`:

| Component | Location | Shared With CPU? |
|-----------|----------|------------------|
| Audio preparation | `benchmark/prepare_audio.py` | ✓ Yes (same audio) |
| Configuration (runs, models) | `benchmark/config.py` | ✓ Yes (WARMUP_RUNS, MODELS) |
| Audio samples | `benchmark/audio_samples/` | ✓ Yes (benchmark_5min.npy) |
| WER calculation | `benchmark/metrics.py` | ✓ Yes (calculate_wer) |
| Statistics | `benchmark/metrics.py` | ✓ Yes (calculate_statistics) |
| CPU-specific metrics | `benchmark_cpu/metrics.py` | ✗ CPU only (timing, CPU util, memory) |
| Comparison logic | Independent implementations | ✗ Hardware-specific output format |

**Rationale**: 
- Audio and configuration are identical between CPU and GPU benchmarks
- Correctness validation (WER) is model-dependent, not hardware-dependent
- Metrics collection differs: GPU uses torch.cuda utilities, CPU uses psutil and time.perf_counter()
- Output formats differ due to different metrics (GPU memory vs CPU utilization)

## Command Reference

### Generate Baseline Benchmarks

```bash
# Tiny model baseline
python -m benchmark_cpu.generate_report --model tiny --output-dir baseline

# Base model baseline
python -m benchmark_cpu.generate_report --model base --output-dir baseline
```

### Generate Candidate Benchmarks

```bash
# After making code changes, benchmark again
python -m benchmark_cpu.generate_report --model tiny --output-dir candidate
python -m benchmark_cpu.generate_report --model base --output-dir candidate
```

### Compare Results

```bash
# Basic comparison
python benchmark_cpu/compare.py \
  --baseline benchmark_cpu/baseline/report_cpu.json \
  --candidate benchmark_cpu/candidate/report_cpu.json

# Save comparison results to JSON
python benchmark_cpu/compare.py \
  --baseline benchmark_cpu/baseline/report_cpu.json \
  --candidate benchmark_cpu/candidate/report_cpu.json \
  --save-json comparison_results.json
```

### Custom Parameters

```bash
# More iterations for more stable measurements (slower)
python -m benchmark_cpu.generate_report \
  --model tiny \
  --output-dir baseline \
  --warmup-runs 5 \
  --measurement-runs 10

# Fewer iterations for faster testing (less stable)
python -m benchmark_cpu.generate_report \
  --model tiny \
  --output-dir candidate \
  --warmup-runs 1 \
  --measurement-runs 3
```

**Default parameters** (in `benchmark/config.py`):
- `WARMUP_RUNS = 2` - Initial runs to warm up CPU cache
- `MEASUREMENT_RUNS = 5` - Measurements for statistics

## Example Outputs

### Example report_cpu.json Structure

A baseline or candidate report contains detailed metrics:

```json
{
  "model": "tiny",
  "hardware": {
    "cpu_model": "Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz",
    "cpu_cores": 8,
    "ram_gb": 32.0
  },
  "audio_duration_sec": 300.0,
  "metrics": {
    "latency_inference_only_mean": 45.2341,
    "latency_inference_only_stddev": 0.8432,
    "latency_inference_only_min": 44.5123,
    "latency_inference_only_max": 46.2912,
    "latency_with_model_load_mean": 45.5762,
    "cpu_utilization_mean": 45.32,
    "cpu_utilization_stddev": 2.14,
    "system_memory_peak_mb": 286,
    "throughput": 6.63
  },
  "correctness": {
    "transcription_text": "a man a plan a canal panama..."
  },
  "measurements": [
    {
      "latency": 45.1234,
      "cpu_utilization": 45.12,
      "memory_mb": 285
    },
    {
      "latency": 45.2912,
      "cpu_utilization": 46.45,
      "memory_mb": 286
    }
  ]
}
```

### Example Comparison Output: PASS Scenario

Improvements detected with no accuracy degradation:

```
CPU Benchmark Comparison
==========================================================================================
Baseline: Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz, 8 cores, 32.0GB RAM
Candidate: Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz, 8 cores, 32.0GB RAM

Metric                         Baseline        Candidate       Improvement    Significant?   
------------------------------------------------------------------------------------------
Inference Latency (s)          45.2±0.8        42.8            -5.3%          YES ✓          
Latency w/ Load (s)            45.6±0.8        43.2            -5.3%          YES ✓          
CPU Utilization (%)            45.3±2.1        48.7            +7.5%          YES ✓          
Peak Memory (MB)               286.0           268.0           -6.3%          YES ✓          
Throughput (RTF)               6.6             7.0             +6.1%          YES ✓          

WER: 0.00 (baseline) vs 0.00 (candidate) - PASS ✓

Overall: PASS ✓ - Significant improvements detected with no accuracy regression
```

**Interpretation**: All metrics improved significantly, transcription quality maintained. Safe to merge.

### Example Comparison Output: INFO Scenario

No significant changes detected:

```
CPU Benchmark Comparison
==========================================================================================
Baseline: Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz, 8 cores, 32.0GB RAM
Candidate: Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz, 8 cores, 32.0GB RAM

Metric                         Baseline        Candidate       Improvement    Significant?   
------------------------------------------------------------------------------------------
Inference Latency (s)          45.2±0.8        45.1            -0.2%          NO             
Latency w/ Load (s)            45.6±0.8        45.5            -0.2%          NO             
CPU Utilization (%)            45.3±2.1        45.8            +1.1%          NO             
Peak Memory (MB)               286.0           285.0           -0.3%          NO             
Throughput (RTF)               6.6             6.6             +0.3%          NO             

WER: 0.00 (baseline) vs 0.00 (candidate) - PASS ✓

Overall: INFO ℹ - No significant changes detected
```

**Interpretation**: Small changes within measurement noise. Code refactoring with no performance impact.

### Example Comparison Output: FAIL Scenario

Regressions detected:

```
CPU Benchmark Comparison
==========================================================================================
Baseline: Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz, 8 cores, 32.0GB RAM
Candidate: Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz, 8 cores, 32.0GB RAM

Metric                         Baseline        Candidate       Improvement    Significant?   
------------------------------------------------------------------------------------------
Inference Latency (s)          45.2±0.8        51.3            +13.5%         YES ✓          
Latency w/ Load (s)            45.6±0.8        51.7            +13.4%         YES ✓          
CPU Utilization (%)            45.3±2.1        38.2            -15.7%         YES ✓          
Peak Memory (MB)               286.0           412.0           +43.9%         YES ✓          
Throughput (RTF)               6.6             5.8             -12.1%         YES ✓          

WER: 0.00 (baseline) vs 0.00 (candidate) - PASS ✓

Overall: FAIL ✗ - Regressions or accuracy degradation detected
```

**Interpretation**: Performance regressed significantly across all metrics. Review implementation, may have introduced performance bottleneck.

## Troubleshooting Guide

### Audio File Not Found

**Error message**:
```
FileNotFoundError: Audio file not found: benchmark/audio_samples/benchmark_5min.npy
```

**Solution**:

1. **Generate audio first**:
   ```bash
   python benchmark/prepare_audio.py
   ```

2. **Verify audio exists**:
   ```bash
   ls -la benchmark/audio_samples/
   ```

3. **Check audio format**:
   ```python
   import numpy as np
   audio = np.load('benchmark/audio_samples/benchmark_5min.npy')
   print(f"Audio shape: {audio.shape}")  # Should be (4800000,)
   print(f"Audio duration: {len(audio) / 16000:.2f}s")  # Should be ~300s
   ```

### High CPU Variability in Measurements

**Symptoms**:
```
Mean Latency: 45.23s
StdDev Latency: 2.45s  ← High variation (>5%)
```

**Causes**:
- Background processes competing for CPU
- Power management throttling
- Thermal throttling
- Insufficient warmup runs
- Other system workloads (disk I/O, network)

**Solutions**:

1. **Increase warmup runs**:
   ```bash
   python -m benchmark_cpu.generate_report \
     --model tiny \
     --output-dir baseline \
     --warmup-runs 5
   ```

2. **Close background processes**:
   ```bash
   # Linux: check running processes
   ps aux | grep python
   kill -9 <process_id>
   ```

3. **Disable power management**:
   ```bash
   # Prevent CPU frequency scaling
   # Linux: uses cpufreq-set if available
   # macOS: disable "Power Nap" in System Preferences
   # Windows: Set High Performance power plan
   ```

4. **Monitor CPU temperature**:
   ```bash
   # Check if thermal throttling is occurring
   watch -n 1 'sensors | grep -i temp'
   # If temp rises above 80°C, let CPU cool before retrying
   ```

5. **Run on isolated CPU cores** (advanced):
   ```bash
   # Use taskset to isolate benchmark to specific cores
   taskset -c 0,1,2,3 python -m benchmark_cpu.generate_report --model tiny --output-dir baseline
   ```

### Model Load Time Unexpectedly High

**Symptoms**:
```
Model load time: 3.2341 seconds  ← First time loading is much slower
```

**Causes**:
- First-time model download from HuggingFace Hub
- Slow disk or network
- Model cache issues

**Solutions**:

1. **Pre-download models**:
   ```python
   import whisper
   whisper.load_model("tiny")   # Downloads to ~/.cache/whisper/
   whisper.load_model("base")
   ```

2. **Check cache directory**:
   ```bash
   ls -lah ~/.cache/whisper/
   du -sh ~/.cache/whisper/
   ```

3. **Clear cache if corrupted**:
   ```bash
   rm -rf ~/.cache/whisper/
   python -c "import whisper; whisper.load_model('tiny')"  # Re-download
   ```

### Report File Not Found

**Error message**:
```
FileNotFoundError: Report file not found: benchmark_cpu/baseline/report_cpu.json
```

**Solutions**:

1. **Generate missing baseline**:
   ```bash
   python -m benchmark_cpu.generate_report --model tiny --output-dir baseline
   ```

2. **Verify report exists**:
   ```bash
   ls -la benchmark_cpu/baseline/
   ls -la benchmark_cpu/candidate/
   ```

3. **Check for errors from generation**:
   Look for error messages in the previous benchmark output. Common issues:
   - Audio file not found
   - Model download failed
   - Insufficient memory
   - Keyboard interrupt (Ctrl+C)

### Insufficient Memory

**Error message**:
```
MemoryError: Unable to allocate X GiB for an array
```

**Causes**:
- System doesn't have enough RAM
- Other processes consuming memory
- Model too large for available memory

**Solutions**:

1. **Reduce background processes**:
   ```bash
   # Check memory usage
   free -h
   
   # Close unnecessary applications
   ```

2. **Use smaller model**:
   ```bash
   # Use tiny instead of base
   python -m benchmark_cpu.generate_report --model tiny --output-dir baseline
   ```

3. **Check available memory**:
   ```python
   import psutil
   mem = psutil.virtual_memory()
   print(f"Available memory: {mem.available / (1024**3):.1f} GB")
   print(f"Total memory: {mem.total / (1024**3):.1f} GB")
   ```

### psutil or whisper Not Found

**Error message**:
```
ModuleNotFoundError: No module named 'psutil'
ModuleNotFoundError: No module named 'whisper'
```

**Solution**:

Install the project with dependencies:

```bash
# Install in development mode
pip install -e ".[dev]"

# Verify installation
python -c "import psutil, whisper; print('OK')"
```

### Comparison Results Seem Off

**Symptoms**:
```
Improvements looking too good or too bad compared to expected changes
```

**Verification steps**:

1. **Verify baseline and candidate reports exist**:
   ```bash
   cat benchmark_cpu/baseline/report_cpu.json | python -m json.tool | head -20
   cat benchmark_cpu/candidate/report_cpu.json | python -m json.tool | head -20
   ```

2. **Check that models match**:
   ```bash
   # Both should show same model (tiny or base)
   grep '"model"' benchmark_cpu/baseline/report_cpu.json
   grep '"model"' benchmark_cpu/candidate/report_cpu.json
   ```

3. **Verify same audio was used**:
   ```bash
   # Audio durations should be nearly identical (within 0.1s)
   grep 'audio_duration_sec' benchmark_cpu/baseline/report_cpu.json
   grep 'audio_duration_sec' benchmark_cpu/candidate/report_cpu.json
   ```

4. **Check transcription quality**:
   ```bash
   # Both should have similar or better WER
   grep -A2 'correctness' benchmark_cpu/baseline/report_cpu.json
   grep -A2 'correctness' benchmark_cpu/candidate/report_cpu.json
   ```

## Best Practices

### 1. Establish Clean Baseline Before Changes

```bash
# Ensure you're on the original code
git checkout main

# Generate baseline for tiny model
python -m benchmark_cpu.generate_report --model tiny --output-dir baseline

# (Optional) Also baseline the base model
python -m benchmark_cpu.generate_report --model base --output-dir baseline
```

### 2. Make Focused Optimizations

Each optimization should target a specific performance bottleneck:

- CPU kernel: Optimize matrix operations
- Memory: Reduce intermediate activations
- Cache: Improve data locality
- Parallelization: Better multi-core utilization

Document your changes:
```bash
git commit -m "Optimize [component]: [specific improvement]

Performance impact:
- Latency: -X%
- CPU utilization: +Y%
- Memory: -Z MB
"
```

### 3. Benchmark the Base Model Too

While tiny model is fast for testing, base model is production-relevant:

```bash
# Compare both models
python -m benchmark_cpu.generate_report --model tiny --output-dir baseline
python -m benchmark_cpu.generate_report --model base --output-dir baseline

python -m benchmark_cpu.generate_report --model tiny --output-dir candidate
python -m benchmark_cpu.generate_report --model base --output-dir candidate

python benchmark_cpu/compare.py --baseline benchmark_cpu/baseline/report_cpu.json --candidate benchmark_cpu/candidate/report_cpu.json
```

### 4. Use Consistent Hardware for Baseline and Candidate

CPU benchmarks are sensitive to:
- CPU frequency scaling
- Background processes
- CPU temperature (thermal throttling)
- Power management settings

**Best practice**: Run baseline and candidate on same machine, same time of day, same conditions.

### 5. Monitor System Health During Benchmarking

```bash
# In separate terminal during benchmark
watch -n 1 'ps aux | head -15 && free -h && sensors | grep -E "Core|Package"'
```

Watch for:
- Other CPU-intensive processes
- Thermal throttling (>80°C)
- Memory pressure (swap usage)

### 6. Document Results in Git

```bash
# Commit baseline results
git add benchmark_cpu/baseline/report_cpu.json
git commit -m "Baseline: tiny model on 8-core i7 (45.23s latency)"

# After optimization
git add benchmark_cpu/candidate/report_cpu.json
git commit -m "Candidate: optimized [X] - 5.3% faster"
```

## Summary

| Task | Command | Expected Time |
|------|---------|----------------|
| Prepare audio (one-time) | `python benchmark/prepare_audio.py` | 1 minute |
| Baseline tiny | `python -m benchmark_cpu.generate_report --model tiny --output-dir baseline` | 2 minutes |
| Baseline base | `python -m benchmark_cpu.generate_report --model base --output-dir baseline` | 4 minutes |
| Candidate tiny | `python -m benchmark_cpu.generate_report --model tiny --output-dir candidate` | 2 minutes |
| Candidate base | `python -m benchmark_cpu.generate_report --model base --output-dir candidate` | 4 minutes |
| Comparison tiny | `python benchmark_cpu/compare.py --baseline benchmark_cpu/baseline/report_cpu.json --candidate benchmark_cpu/candidate/report_cpu.json` | <1 minute |
| **Total (first time)** | Both models, baseline + candidate + comparison | ~13 minutes |
| **Total (subsequent)** | After code change: candidate + comparison | ~6-8 minutes |

---

For questions or issues, refer to the Troubleshooting Guide section above.
