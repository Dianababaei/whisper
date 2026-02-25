"""
CPU profiling script for Whisper transcription hotspot analysis.

This script profiles Whisper transcription on CPU using Python's cProfile
to identify performance bottlenecks and hotspot functions.

Functionality:
- Loads a Whisper model on CPU (forced device='cpu')
- Loads audio from a numpy file
- Profiles the model.transcribe() call using cProfile
- Saves profile data to benchmark_cpu/{output_dir}/profile.stats
- Generates a flamegraph-style text output to benchmark_cpu/{output_dir}/profile.txt
- Prints a console summary showing:
  * Total execution time
  * Top 30 functions by cumulative time
  * Top 30 functions by self time (tottime)

Usage examples:
    # Profile tiny model baseline
    python -m benchmark_cpu.profile --model tiny --output-dir baseline

    # Profile base model candidate
    python -m benchmark_cpu.profile --model base --output-dir candidate

    # Profile with custom audio file
    python -m benchmark_cpu.profile --model tiny --output-dir baseline --audio-file custom_audio.npy
"""

import argparse
import cProfile
import os
import pstats
import sys
from io import StringIO

import numpy as np
import whisper


def parse_args():
    """
    Parse command-line arguments.
    
    Returns:
        argparse.Namespace: Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description='Profile Whisper transcription on CPU to identify hotspots',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Profile tiny model baseline
  python -m benchmark_cpu.profile --model tiny --output-dir baseline

  # Profile base model candidate
  python -m benchmark_cpu.profile --model base --output-dir candidate

  # Profile with custom audio file
  python -m benchmark_cpu.profile --model tiny --output-dir baseline --audio-file custom_audio.npy
        """
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default='tiny',
        choices=['tiny', 'base'],
        help='Whisper model name to profile (default: tiny)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='baseline',
        choices=['baseline', 'candidate'],
        help='Output directory for profile data (default: baseline)'
    )
    
    parser.add_argument(
        '--audio-file',
        type=str,
        default='benchmark/audio_samples/benchmark_5min.npy',
        help='Path to audio file (default: benchmark/audio_samples/benchmark_5min.npy)'
    )
    
    return parser.parse_args()


def load_audio(audio_file):
    """
    Load audio from numpy file.
    
    Args:
        audio_file: Path to the audio numpy file
    
    Returns:
        numpy.ndarray: Audio array
    
    Raises:
        FileNotFoundError: If audio file doesn't exist
        Exception: If audio loading fails
    """
    if not os.path.exists(audio_file):
        raise FileNotFoundError(f"Audio file not found: {audio_file}")
    
    try:
        audio = np.load(audio_file)
        return audio
    except Exception as e:
        raise Exception(f"Failed to load audio file: {e}")


def profile_transcription(model, audio):
    """
    Profile the model.transcribe() call using cProfile.
    
    Args:
        model: Loaded Whisper model
        audio: Audio array to transcribe
    
    Returns:
        cProfile.Profile: Profile object with collected statistics
    """
    profiler = cProfile.Profile()
    
    # Start profiling
    profiler.enable()
    
    # Run transcription (this is what we're profiling)
    _ = model.transcribe(audio, verbose=False)
    
    # Stop profiling
    profiler.disable()
    
    return profiler


def save_profile_stats(profiler, output_path):
    """
    Save profile statistics to a file.
    
    Args:
        profiler: cProfile.Profile object
        output_path: Path to save the stats file
    """
    profiler.dump_stats(output_path)
    print(f"  Saved profile stats to: {output_path}")


def generate_flamegraph_text(profiler, output_path):
    """
    Generate and save a flamegraph-style text output.
    
    Args:
        profiler: cProfile.Profile object
        output_path: Path to save the text file
    """
    with open(output_path, 'w') as f:
        stats = pstats.Stats(profiler, stream=f)
        stats.strip_dirs()
        stats.sort_stats('cumulative')
        
        f.write("=" * 80 + "\n")
        f.write("PROFILE REPORT - SORTED BY CUMULATIVE TIME\n")
        f.write("=" * 80 + "\n\n")
        
        stats.print_stats(50)  # Top 50 functions
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("PROFILE REPORT - SORTED BY TOTAL TIME (SELF TIME)\n")
        f.write("=" * 80 + "\n\n")
        
        stats.sort_stats('tottime')
        stats.print_stats(50)  # Top 50 functions
    
    print(f"  Saved flamegraph-style text to: {output_path}")


def print_console_summary(profiler):
    """
    Print a console summary with top functions by cumulative and self time.
    
    Args:
        profiler: cProfile.Profile object
    """
    # Create stats object
    stats = pstats.Stats(profiler)
    stats.strip_dirs()
    
    # Calculate total time
    total_time = 0.0
    for func, (cc, nc, tt, ct, callers) in stats.stats.items():
        total_time = max(total_time, ct)
    
    print("\n" + "=" * 80)
    print("PROFILING SUMMARY")
    print("=" * 80)
    print(f"\nTotal execution time: {total_time:.4f} seconds")
    
    # Print top 30 by cumulative time
    print("\n" + "-" * 80)
    print("TOP 30 FUNCTIONS BY CUMULATIVE TIME")
    print("-" * 80)
    
    # Capture output to string buffer
    stream = StringIO()
    stats_cum = pstats.Stats(profiler, stream=stream)
    stats_cum.strip_dirs()
    stats_cum.sort_stats('cumulative')
    stats_cum.print_stats(30)
    
    # Print the output
    print(stream.getvalue())
    
    # Print top 30 by self time
    print("\n" + "-" * 80)
    print("TOP 30 FUNCTIONS BY SELF TIME (TOTTIME)")
    print("-" * 80)
    
    # Capture output to string buffer
    stream = StringIO()
    stats_tot = pstats.Stats(profiler, stream=stream)
    stats_tot.strip_dirs()
    stats_tot.sort_stats('tottime')
    stats_tot.print_stats(30)
    
    # Print the output
    print(stream.getvalue())
    
    print("=" * 80)


def main():
    """
    Main function to orchestrate profiling workflow.
    
    Returns:
        int: Exit code (0 for success, 1 for failure)
    """
    try:
        # Parse arguments
        args = parse_args()
        
        # Force CPU mode
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        print("CPU mode forced (CUDA_VISIBLE_DEVICES='')")
        
        # Load audio
        print(f"\nLoading audio from {args.audio_file}...")
        try:
            audio = load_audio(args.audio_file)
            audio_duration = len(audio) / 16000.0  # Assuming 16kHz sample rate
            print(f"  Audio duration: {audio_duration:.2f} seconds")
        except FileNotFoundError as e:
            print(f"Error: {e}")
            print("\nPlease ensure the audio file exists. You can generate it using:")
            print("  python -m benchmark.prepare_audio")
            return 1
        except Exception as e:
            print(f"Error loading audio: {e}")
            return 1
        
        # Load model
        print(f"\nLoading '{args.model}' model on CPU...")
        try:
            model = whisper.load_model(args.model, device='cpu')
            print(f"  Model '{args.model}' loaded successfully")
        except Exception as e:
            print(f"Error loading model: {e}")
            return 1
        
        # Profile transcription
        print(f"\nProfiling transcription (this may take a while)...")
        try:
            profiler = profile_transcription(model, audio)
            print("  Profiling completed successfully")
        except Exception as e:
            print(f"Error during profiling: {e}")
            return 1
        
        # Create output directory
        output_dir = os.path.join('benchmark_cpu', args.output_dir)
        os.makedirs(output_dir, exist_ok=True)
        
        # Save profile stats
        print(f"\nSaving profile data to {output_dir}/...")
        stats_path = os.path.join(output_dir, 'profile.stats')
        save_profile_stats(profiler, stats_path)
        
        # Generate flamegraph text
        text_path = os.path.join(output_dir, 'profile.txt')
        generate_flamegraph_text(profiler, text_path)
        
        # Print console summary
        print_console_summary(profiler)
        
        print(f"\n✓ Profiling complete! Results saved to {output_dir}/")
        return 0
        
    except KeyboardInterrupt:
        print("\n\nProfiling interrupted by user")
        return 1
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
