"""
Configuration constants for Whisper transcription benchmarking.
"""

# Benchmark execution parameters
WARMUP_RUNS = 2
MEASUREMENT_RUNS = 5

# Audio parameters
AUDIO_DURATION_TARGET = 300  # seconds
SAMPLE_RATE = 16000  # Hz

# Models to benchmark
MODELS = ['tiny', 'base']

# Audio duration tolerance for verification
AUDIO_DURATION_TOLERANCE = 1.0  # seconds
