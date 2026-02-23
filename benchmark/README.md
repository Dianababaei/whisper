# Whisper GPU Transcription Benchmark Suite

A comprehensive benchmarking framework for measuring and comparing Whisper transcription performance on GPU hardware. This suite enables developers to evaluate optimization changes through controlled performance testing and statistical analysis.

## Overview and Purpose

The Whisper GPU Transcription Benchmark Suite provides a structured workflow for:

- **Measuring baseline performance** of Whisper models on target hardware
- **Quantifying optimization impact** after code changes
- **Ensuring transcription correctness** through Word Error Rate (WER) validation
- **Detecting statistically significant improvements** using rigorous statistical methods
- **Tracking GPU memory and latency metrics** for both inference and model loading

### Target Hardware

- **GPU**: NVIDIA RTX 3050
- **VRAM**: 4GB
- **Audio Sample**: 5-minute mono audio at 16kHz (16MB)

### Supported Models

- `tiny` - Fast, lightweight model
- `base` - Balanced performance/accuracy model

## Hardware Requirements

### Required Equipment

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | NVIDIA with 4GB VRAM | RTX 3050 or better |
| System RAM | 8GB | 16GB+ |
| Python | 3.8+ | 3.10+ |
| CUDA | 11.8+ | 12.0+ |

### Software Dependencies

The benchmark suite requires these Python packages:

```
torch>=2.0.0          # PyTorch with CUDA support
numpy>=1.21.0         # Numerical computing
openai-whisper>=20230314  # Whisper ASR model
```

Install the Whisper project with benchmark dependencies:

```bash
pip install -e ".[dev,benchmark]"
```

Or manually install required packages:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install numpy openai-whisper
```

## Setup Instructions

### 1. Verify CUDA Installation

Before running benchmarks, confirm CUDA is properly installed:

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name()}')"
```

**Expected output:**
```
CUDA available: True
GPU: NVIDIA RTX 3050
```

If CUDA is not available, install PyTorch with CUDA support:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 2. Prepare Audio Sample

Generate the 5-minute benchmark audio sample:

```bash
python benchmark/prepare_audio.py
```

**Expected output:**
```
Audio duration: 300.00 seconds
Target duration: 300 seconds
Tolerance: ±1.0 seconds
Verification: PASS
File size: 16.00 MB
```

This creates `benchmark/audio_samples/benchmark_5min.npy` - a reproducible 5-minute audio sample used for all benchmarks.

**Note**: To regenerate audio (force overwrite existing file):

```bash
python benchmark/prepare_audio.py --force
```

### 3. Understand Directory Structure

```
benchmark/
├── README.md                          # This file
├── prepare_audio.py                   # Audio preparation script
├── generate_report.py                 # Benchmark execution script
├── compare.py                         # Comparison analysis script
├── config.py                          # Configuration constants
├── metrics.py                         # Metrics calculation utilities
├── audio_samples/                     # Generated audio samples
│   └── benchmark_5min.npy            # 5-minute benchmark audio
├── baseline/                          # Baseline benchmark results
│   ├── report_tiny.json              # Tiny model baseline
│   └── report_base.json              # Base model baseline
└── candidate/                         # Candidate benchmark results
    ├── report_tiny.json              # Tiny model after changes
    └── report_base.json              # Base model after changes
```

## Complete Usage Workflow

The benchmark suite follows a 4-step process to measure optimization impact:

### Step 1: Prepare Audio Sample

Generate the reproducible 5-minute benchmark audio:

```bash
python benchmark/prepare_audio.py
```

This step is required once per setup. The audio sample is then reused for all subsequent benchmarks.

### Step 2: Generate Baseline Benchmark

Establish baseline performance metrics with the unmodified code:

```bash
# Benchmark tiny model
python benchmark/generate_report.py \
  --model tiny \
  --output-dir baseline \
  --audio-file benchmark/audio_samples/benchmark_5min.npy

# Benchmark base model
python benchmark/generate_report.py \
  --model base \
  --output-dir baseline \
  --audio-file benchmark/audio_samples/benchmark_5min.npy
```

**Expected output:**
```
Loading audio from benchmark/audio_samples/benchmark_5min.npy...
  Audio duration: 300.00 seconds
Measuring model load time for 'tiny'...
  Model load time: 2.1543 seconds
Loading 'tiny' model for benchmarking...
Running 2 warmup iterations...
Running 5 measurement iterations...

============================================================
BENCHMARK RESULTS
============================================================
Model: tiny
GPU: NVIDIA RTX 3050
Audio Duration: 300.00s
Mean Latency (inference only): 14.2356s
StdDev Latency: 0.1234s
Mean Latency (with model load): 16.3899s
Peak GPU Memory: 1256 MB
Throughput: 21.08x real-time
============================================================

Report saved to benchmark/baseline/report_tiny.json
```

**Duration**: ~2-3 minutes per model

### Step 3: Make Code Changes

Implement your optimizations to the Whisper codebase:

```bash
# Edit source code
nano whisper/model.py
# Or use your preferred editor
```

Typical optimization areas:
- Model architecture modifications
- Inference kernel optimizations
- Memory allocation strategies
- Batch processing improvements

### Step 4: Generate Candidate Benchmark and Compare

Measure performance with your changes:

```bash
# Benchmark tiny model with changes
python benchmark/generate_report.py \
  --model tiny \
  --output-dir candidate \
  --audio-file benchmark/audio_samples/benchmark_5min.npy

# Compare baseline vs. candidate
python benchmark/compare.py \
  --baseline baseline/report_tiny.json \
  --candidate candidate/report_tiny.json \
  --wer-threshold 1.0
```

**Expected output:**
```
Benchmark Comparison: tiny model
============================================================

Performance Metrics:
- Latency (inference): -5.21% (SIGNIFICANT)
- Latency (with load): -4.89% (SIGNIFICANT)
- GPU Memory: -8.34% (SIGNIFICANT)
- Throughput: +5.51% (SIGNIFICANT)

Correctness Validation:
- Word Error Rate: 0.15% (PASS - threshold 1.0%)

Overall: PASS
```

### Optional: Custom Measurement Parameters

Adjust the number of warmup and measurement runs:

```bash
# More iterations for more stable measurements
python benchmark/generate_report.py \
  --model tiny \
  --output-dir baseline \
  --audio-file benchmark/audio_samples/benchmark_5min.npy \
  --warmup-runs 5 \
  --measurement-runs 10

# Fewer iterations for faster testing (less stable)
python benchmark/generate_report.py \
  --model tiny \
  --output-dir candidate \
  --audio-file benchmark/audio_samples/benchmark_5min.npy \
  --warmup-runs 1 \
  --measurement-runs 3
```

**Default parameters** (in `benchmark/config.py`):
- `WARMUP_RUNS = 2` - Initial runs to stabilize GPU state
- `MEASUREMENT_RUNS = 5` - Measurements for statistics

## Metrics Interpretation Guide

### Latency Metrics

#### latency_inference_only_mean / latency_inference_only_stddev

**Definition**: Time to transcribe audio, excluding model loading

**Unit**: Seconds

**Direction**: Lower is better

**Interpretation**:
- Represents pure transcription performance
- Excludes one-time model loading cost
- Important for streaming/repeated transcription scenarios

**Example**:
- Baseline: 14.24s (std: 0.12s)
- Candidate: 13.49s (std: 0.11s)
- Improvement: 5.27% faster

#### latency_with_model_load_mean

**Definition**: Total time including model loading

**Unit**: Seconds

**Direction**: Lower is better

**Interpretation**:
- Represents real-world transcription cost
- Includes model loading for cold-start scenarios
- Useful for one-shot transcription applications

**Example**:
- Baseline: 16.39s (includes 2.15s model load)
- Candidate: 15.61s (includes 2.05s model load)
- Improvement: 4.75% faster

### Memory Metrics

#### gpu_memory_peak_mb

**Definition**: Peak GPU memory allocated during transcription

**Unit**: Megabytes (MB)

**Direction**: Lower is better

**Interpretation**:
- Maximum memory needed during inference
- Determines hardware compatibility (e.g., 4GB VRAM limit)
- Indicates memory efficiency of optimizations

**Typical values**:
| Model | Typical Peak Memory |
|-------|-------------------|
| tiny | 700-900 MB |
| base | 1000-1500 MB |

**Example**:
- Baseline: 1256 MB
- Candidate: 1151 MB
- Improvement: 8.34% less memory (105 MB saved)

### Throughput Metric

#### throughput

**Definition**: Audio duration / processing time ratio

**Unit**: Multiple of real-time (x real-time)

**Direction**: Higher is better

**Interpretation**:
- `1.0x` = real-time processing (1 sec audio = 1 sec processing)
- `2.0x` = 2x real-time (1 sec audio = 0.5 sec processing)
- `0.5x` = 0.5x real-time (1 sec audio = 2 sec processing)

**Example**:
- Baseline: 21.08x real-time (300s audio processed in 14.2s)
- Candidate: 22.22x real-time (300s audio processed in 13.5s)
- Improvement: 5.41% faster

### Correctness Metric

#### Word Error Rate (WER)

**Definition**: Percentage of words that differ between reference and hypothesis transcripts

**Unit**: Percentage (%)

**Direction**: Lower is better

**Formula**: 
```
WER = (Substitutions + Insertions + Deletions) / Reference_Words × 100
```

**Interpretation**:
- `0%` = Perfect transcription match
- `<1%` = Excellent, imperceptible differences
- `1-5%` = Acceptable, minor errors
- `>5%` = Significant quality degradation

**Default threshold**: 1.0%

**Example**:
- Reference: "the quick brown fox jumps" (5 words)
- Hypothesis: "the quick brown dog jumps" (1 substitution)
- WER: (1 / 5) × 100 = 20%

### Improvement Thresholds

| Metric | Significant Threshold | Practical Threshold |
|--------|---------------------|-------------------|
| Latency | >2× stddev (typically 0.2-0.3%) | >5% improvement |
| Memory | >2× stddev (typically 0.2-0.3%) | >5% improvement |
| Throughput | >2× stddev (typically 0.2-0.3%) | >5% improvement |
| WER | - | <1% (default) |

## Understanding Statistical Significance

The benchmark suite uses the **2-sigma rule** to determine statistical significance:

```
Significant if: |improvement %| > 2 × baseline_stddev
```

### Why Statistical Significance Matters

When running repeated measurements, natural variation occurs. The 2-sigma rule ensures improvements are real, not just noise.

### Example

**Scenario**: Baseline latency = 14.24s ± 0.12s (stddev)

Significance threshold: 2 × 0.12 = 0.24%

**Candidate results**:
- **0.10% improvement**: NOT significant (below 0.24% threshold)
  - Output: `-0.10%` (no "(SIGNIFICANT)" marker)
  - Interpretation: Could be measurement noise

- **0.30% improvement**: SIGNIFICANT (above 0.24% threshold)
  - Output: `-0.30% (SIGNIFICANT)`
  - Interpretation: Real improvement, likely due to code changes

- **5.00% improvement**: SIGNIFICANT (well above threshold)
  - Output: `-5.00% (SIGNIFICANT)`
  - Interpretation: Substantial improvement

### Reading Comparison Output

```
Performance Metrics:
- Latency (inference): -5.21% (SIGNIFICANT)  ← Large improvement, statistically significant
- Latency (with load): -0.15%                ← Small improvement, not significant
- GPU Memory: -8.34% (SIGNIFICANT)           ← Large improvement, statistically significant
- Throughput: +5.51% (SIGNIFICANT)           ← Large improvement, statistically significant
```

## Example Outputs

### Example report_tiny.json Structure

A benchmark report contains hardware info, metrics, and detailed iteration data:

```json
{
  "model": "tiny",
  "hardware": {
    "gpu": "NVIDIA RTX 3050",
    "vram_gb": 4
  },
  "audio_duration_sec": 300.0,
  "metrics": {
    "latency_inference_only_mean": 14.2356,
    "latency_inference_only_stddev": 0.1234,
    "latency_with_model_load_mean": 16.3899,
    "model_load_time": 2.1543,
    "gpu_memory_peak_mb": 1256,
    "throughput": 21.08
  },
  "correctness": {
    "transcription_text": "a man, a plan, a canal panama..."
  },
  "iterations": [
    {
      "iteration": 1,
      "latency": 14.1523,
      "memory_mb": 1256
    },
    {
      "iteration": 2,
      "latency": 14.3189,
      "memory_mb": 1250
    },
    {
      "iteration": 3,
      "latency": 14.2234,
      "memory_mb": 1254
    },
    {
      "iteration": 4,
      "latency": 14.1876,
      "memory_mb": 1255
    },
    {
      "iteration": 5,
      "latency": 14.2543,
      "memory_mb": 1251
    }
  ]
}
```

### Example Comparison Output: PASS Scenario

```
Benchmark Comparison: tiny model
============================================================

Performance Metrics:
- Latency (inference): -5.21% (SIGNIFICANT)
- Latency (with load): -4.89% (SIGNIFICANT)
- GPU Memory: -8.34% (SIGNIFICANT)
- Throughput: +5.51% (SIGNIFICANT)

Correctness Validation:
- Word Error Rate: 0.15% (PASS - threshold 1.0%)

Overall: PASS
```

**Interpretation**: All metrics improved significantly, transcription quality maintained. Safe to merge.

### Example Comparison Output: FAIL Scenario (Quality)

```
Benchmark Comparison: tiny model
============================================================

Performance Metrics:
- Latency (inference): +1.23% (SIGNIFICANT)
- Latency (with load): +0.98%
- GPU Memory: -2.15%
- Throughput: -1.20%

Correctness Validation:
- Word Error Rate: 3.45% (FAIL - threshold 1.0%)

Overall: FAIL
```

**Interpretation**: Performance improved but transcription quality degraded significantly. Reject changes or raise WER threshold if acceptable.

### Example Comparison Output: FAIL Scenario (Regression)

```
Benchmark Comparison: base model
============================================================

Performance Metrics:
- Latency (inference): +8.75% (SIGNIFICANT)
- Latency (with load): +7.52% (SIGNIFICANT)
- GPU Memory: +12.34% (SIGNIFICANT)
- Throughput: -8.05% (SIGNIFICANT)

Correctness Validation:
- Word Error Rate: 0.08% (PASS - threshold 1.0%)

Overall: FAIL
```

**Interpretation**: Performance regressed significantly. Transcription quality maintained but speed/memory got worse. Review implementation.

## Troubleshooting Guide

### CUDA Out of Memory Error

**Error message**:
```
RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB.
```

**Causes**:
- GPU memory insufficient for model + audio
- Other processes using GPU memory
- Measurement runs too numerous

**Solutions**:

1. **Reduce measurement runs**:
   ```bash
   python benchmark/generate_report.py \
     --model tiny \
     --output-dir candidate \
     --audio-file benchmark/audio_samples/benchmark_5min.npy \
     --warmup-runs 1 \
     --measurement-runs 3
   ```

2. **Check GPU memory usage**:
   ```bash
   nvidia-smi  # Shows memory allocation per process
   ```

3. **Close other GPU processes**:
   - Jupyter notebooks
   - Other benchmarks
   - GUI applications (if using GPU)

4. **Use smaller model**:
   ```bash
   # Instead of base model
   python benchmark/generate_report.py \
     --model tiny \
     --output-dir candidate \
     --audio-file benchmark/audio_samples/benchmark_5min.npy
   ```

5. **Clear GPU cache**:
   ```python
   import torch
   torch.cuda.empty_cache()
   ```

### High Variance in Measurements

**Symptoms**:
```
Mean Latency: 14.24s
StdDev Latency: 1.45s  ← High variation (>10%)
```

**Causes**:
- GPU thermal throttling
- Background processes competing for GPU
- Insufficient warmup runs
- Other system processes (disk I/O, network)

**Solutions**:

1. **Increase warmup runs**:
   ```bash
   python benchmark/generate_report.py \
     --model tiny \
     --output-dir baseline \
     --audio-file benchmark/audio_samples/benchmark_5min.npy \
     --warmup-runs 5
   ```

2. **Close background processes**:
   ```bash
   # Linux: check and kill processes
   ps aux | grep python
   kill -9 <process_id>
   ```

3. **Disable power management**:
   ```bash
   # May require sudo
   sudo nvidia-smi -pm 1  # Enable persistence mode
   ```

4. **Run multiple times and average**:
   ```bash
   # Run baseline multiple times
   for i in {1..3}; do
     python benchmark/generate_report.py \
       --model tiny \
       --output-dir baseline_run$i \
       --audio-file benchmark/audio_samples/benchmark_5min.npy
   done
   ```

5. **Check GPU temperature**:
   ```bash
   watch -n 1 nvidia-smi  # Monitor temperature
   ```
   If temperature rises above 80°C during benchmarking, let GPU cool before retrying.

### Word Error Rate Threshold Failure

**Error message**:
```
Word Error Rate: 2.34% (FAIL - threshold 1.0%)
Overall: FAIL
```

**Causes**:
- Changes inadvertently affected transcription
- Model output format changed
- Text normalization issue

**Solutions**:

1. **Increase WER threshold** (if acceptable quality degradation):
   ```bash
   python benchmark/compare.py \
     --baseline baseline/report_tiny.json \
     --candidate candidate/report_tiny.json \
     --wer-threshold 3.0
   ```

2. **Inspect transcription differences**:
   ```python
   import json
   
   with open('baseline/report_tiny.json') as f:
       baseline = json.load(f)
   with open('candidate/report_tiny.json') as f:
       candidate = json.load(f)
   
   print("Baseline:", baseline['correctness']['transcription_text'][:200])
   print("Candidate:", candidate['correctness']['transcription_text'][:200])
   ```

3. **Verify model output changes**:
   - Check if model structure changed
   - Verify text post-processing is identical
   - Compare transcription on other audio samples

4. **Review code changes**:
   - Ensure no changes to decoding logic
   - Check for quantization issues
   - Verify attention mechanisms unchanged

### Report File Not Found

**Error message**:
```
FileNotFoundError: Report file not found: baseline/report_tiny.json
```

**Causes**:
- Baseline report not generated yet
- Wrong path/filename
- Report saved to different directory

**Solutions**:

1. **Generate missing baseline**:
   ```bash
   python benchmark/generate_report.py \
     --model tiny \
     --output-dir baseline \
     --audio-file benchmark/audio_samples/benchmark_5min.npy
   ```

2. **Verify file paths**:
   ```bash
   ls -la benchmark/baseline/
   ls -la benchmark/candidate/
   ```

3. **Use absolute paths if needed**:
   ```bash
   python benchmark/compare.py \
     --baseline $(pwd)/benchmark/baseline/report_tiny.json \
     --candidate $(pwd)/benchmark/candidate/report_tiny.json
   ```

### Model Load Time Unexpectedly High

**Symptoms**:
```
Model load time: 8.5432 seconds  ← First time loading
```

**Causes**:
- First-time model download from HuggingFace
- Model download interrupted
- File system cache issues

**Solutions**:

1. **Pre-download model**:
   ```python
   import whisper
   whisper.load_model("tiny")  # Download happens here
   ```

2. **Check cache directory**:
   ```bash
   ls ~/.cache/whisper/  # Model cache location
   ```

3. **Manual model download**:
   ```bash
   python -c "import whisper; whisper.load_model('tiny')"
   ```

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
   print(f"Audio shape: {audio.shape}")  # Should be (4800000,) for 300s at 16kHz
   print(f"Audio duration: {len(audio) / 16000:.2f}s")
   ```

## Best Practices

### 1. Establish Clean Baseline

Before making changes:

```bash
# Ensure clean state
git checkout main
python benchmark/generate_report.py \
  --model tiny \
  --output-dir baseline \
  --audio-file benchmark/audio_samples/benchmark_5min.npy
```

### 2. Use Same Audio for All Comparisons

Always use the same audio sample:

```bash
# Always this file
--audio-file benchmark/audio_samples/benchmark_5min.npy
```

### 3. Run Multiple Iterations

Use default parameters for stable statistics:

```bash
# Default: 2 warmup, 5 measurement runs
# Provides good balance between speed and stability
python benchmark/generate_report.py \
  --model tiny \
  --output-dir baseline \
  --audio-file benchmark/audio_samples/benchmark_5min.npy
```

### 4. Check Thresholds Before Accepting Changes

Review the improvement thresholds:

```bash
# Only accept if:
# 1. Performance improved significantly (>2× stddev)
# 2. WER < 1.0% (or your custom threshold)
# 3. Memory usage acceptable
python benchmark/compare.py \
  --baseline baseline/report_tiny.json \
  --candidate candidate/report_tiny.json \
  --wer-threshold 1.0
```

### 5. Document Performance Baseline

Keep baseline reports in version control:

```bash
git add benchmark/baseline/
git commit -m "Add performance baseline for tiny model (14.24s latency)"
```

### 6. Monitor Temperature During Benchmarking

Check GPU isn't thermal throttling:

```bash
watch -n 1 nvidia-smi  # In separate terminal
# Watch Temperature column - should stay below 75°C
```

## Advanced Usage

### Benchmarking Both Models

Compare tiny vs base model performance:

```bash
# Baseline: both models
python benchmark/generate_report.py \
  --model tiny \
  --output-dir baseline \
  --audio-file benchmark/audio_samples/benchmark_5min.npy

python benchmark/generate_report.py \
  --model base \
  --output-dir baseline \
  --audio-file benchmark/audio_samples/benchmark_5min.npy

# After changes: both models
python benchmark/generate_report.py \
  --model tiny \
  --output-dir candidate \
  --audio-file benchmark/audio_samples/benchmark_5min.npy

python benchmark/generate_report.py \
  --model base \
  --output-dir candidate \
  --audio-file benchmark/audio_samples/benchmark_5min.npy

# Compare both
python benchmark/compare.py \
  --baseline baseline/report_tiny.json \
  --candidate candidate/report_tiny.json

python benchmark/compare.py \
  --baseline baseline/report_base.json \
  --candidate candidate/report_base.json
```

### Custom Audio Files

Use your own audio for testing:

```bash
python benchmark/generate_report.py \
  --model tiny \
  --output-dir candidate \
  --audio-file /path/to/your/audio.mp3
```

Supported formats: WAV, MP3, FLAC, OGG (via ffmpeg)

### Adjusting WER Threshold

Set custom threshold if slight quality degradation is acceptable:

```bash
# Allow up to 2% WER degradation
python benchmark/compare.py \
  --baseline baseline/report_tiny.json \
  --candidate candidate/report_tiny.json \
  --wer-threshold 2.0
```

## Summary

| Task | Command | Expected Time |
|------|---------|----------------|
| Prepare audio | `python benchmark/prepare_audio.py` | 1 minute |
| Baseline benchmark (tiny) | `python benchmark/generate_report.py --model tiny --output-dir baseline --audio-file benchmark/audio_samples/benchmark_5min.npy` | 2-3 minutes |
| Baseline benchmark (base) | Same as above, `--model base` | 5-7 minutes |
| Candidate benchmark | Same as baseline, `--output-dir candidate` | 2-3 minutes |
| Comparison | `python benchmark/compare.py --baseline baseline/report_tiny.json --candidate candidate/report_tiny.json` | <1 minute |
| **Total (both models, first run)** | | ~15-20 minutes |
| **Total (both models, subsequent)** | | ~15-20 minutes |

---

For questions or issues, check the Troubleshooting Guide section above.
