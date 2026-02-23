"""
Prepare audio samples for Whisper transcription benchmarking.

This module generates reproducible audio samples by loading a reference audio file
and concatenating it to reach a target duration. The generated audio is saved as
a NumPy array for consistent use across benchmark runs.
"""

import os
import sys
import numpy as np

from .config import (
    AUDIO_DURATION_TARGET,
    AUDIO_DURATION_TOLERANCE,
    MEASUREMENT_RUNS,
    MODELS,
    SAMPLE_RATE,
    WARMUP_RUNS,
)

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
REFERENCE_AUDIO_PATH = os.path.join(PROJECT_ROOT, 'tests', 'jfk.flac')
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'audio_samples')
OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'benchmark_5min.npy')


def verify_audio_duration(audio: np.ndarray, sr: int = SAMPLE_RATE, tolerance: float = AUDIO_DURATION_TOLERANCE) -> bool:
    """
    Verify that the audio duration is approximately equal to the target duration.
    
    Parameters
    ----------
    audio : np.ndarray
        The audio array to verify
    sr : int
        Sample rate in Hz (default: 16000)
    tolerance : float
        Tolerance in seconds (default: AUDIO_DURATION_TOLERANCE)
    
    Returns
    -------
    bool
        True if duration is within tolerance of AUDIO_DURATION_TARGET, False otherwise
    """
    duration = len(audio) / sr
    is_valid = abs(duration - AUDIO_DURATION_TARGET) <= tolerance
    
    print(f"Audio duration: {duration:.2f} seconds")
    print(f"Target duration: {AUDIO_DURATION_TARGET} seconds")
    print(f"Tolerance: ±{tolerance} seconds")
    print(f"Verification: {'PASS' if is_valid else 'FAIL'}")
    
    return is_valid


def prepare_audio(output_path: str = OUTPUT_FILE, force: bool = False) -> bool:
    """
    Prepare benchmark audio by loading and concatenating the reference audio.
    
    Parameters
    ----------
    output_path : str
        Path where the audio array should be saved
    force : bool
        If True, regenerate audio even if it already exists
    
    Returns
    -------
    bool
        True if audio was successfully prepared, False otherwise
    """
    try:
        # Check if reference audio exists
        if not os.path.exists(REFERENCE_AUDIO_PATH):
            print(f"Error: Reference audio not found at {REFERENCE_AUDIO_PATH}")
            return False
        
        # Load whisper module
        try:
            from whisper.audio import load_audio
        except ImportError as e:
            print(f"Error: Failed to import whisper module: {e}")
            print("Make sure whisper is installed and available in the Python path")
            return False
        
        # Check if output already exists and skip if not forcing
        if os.path.exists(output_path) and not force:
            print(f"Audio file already exists at {output_path}")
            audio = np.load(output_path)
            print("\nVerifying existing audio:")
            verify_audio_duration(audio)
            return True
        
        print(f"Loading reference audio from {REFERENCE_AUDIO_PATH}...")
        audio = load_audio(REFERENCE_AUDIO_PATH, sr=SAMPLE_RATE)
        
        # Calculate how many times to loop the audio
        duration = len(audio) / SAMPLE_RATE
        loop_count = int(np.ceil(AUDIO_DURATION_TARGET / duration))
        
        print(f"Reference audio duration: {duration:.2f} seconds")
        print(f"Loop count: {loop_count}")
        
        # Concatenate audio
        print("Concatenating audio...")
        audio = np.concatenate([audio] * loop_count)
        
        # Trim to exact target duration (if we overshot)
        target_samples = AUDIO_DURATION_TARGET * SAMPLE_RATE
        if len(audio) > target_samples:
            audio = audio[:target_samples]
        
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Save audio
        print(f"Saving audio to {output_path}...")
        np.save(output_path, audio)
        
        # Verify the saved audio
        print("\nVerifying generated audio:")
        verify_audio_duration(audio)
        
        # Check file size
        file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"File size: {file_size_mb:.2f} MB")
        
        return True
    
    except Exception as e:
        print(f"Error during audio preparation: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # Parse command line arguments
    force = "--force" in sys.argv or "-f" in sys.argv
    
    print("=" * 60)
    print("Whisper Benchmark Audio Preparation")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  - Target duration: {AUDIO_DURATION_TARGET} seconds")
    print(f"  - Sample rate: {SAMPLE_RATE} Hz")
    print(f"  - Output: {OUTPUT_FILE}")
    print(f"  - Warmup runs: {WARMUP_RUNS}")
    print(f"  - Measurement runs: {MEASUREMENT_RUNS}")
    print(f"  - Models: {', '.join(MODELS)}")
    print("=" * 60)
    
    success = prepare_audio(force=force)
    
    if success:
        print("\n" + "=" * 60)
        print("Audio preparation completed successfully!")
        print("=" * 60)
        sys.exit(0)
    else:
        print("\n" + "=" * 60)
        print("Audio preparation failed!")
        print("=" * 60)
        sys.exit(1)
