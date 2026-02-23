"""
Comparison script for analyzing performance differences between baseline and candidate benchmarks.

This script:
1. Loads baseline and candidate JSON benchmark reports
2. Validates compatibility (same model, same audio duration)
3. Calculates performance improvements (latency, memory, throughput)
4. Determines statistical significance using 2-sigma rule
5. Validates correctness via Word Error Rate (WER) calculation
6. Outputs human-readable comparison with pass/fail status

Usage:
    python benchmark/compare.py --baseline path/to/baseline/report.json --candidate path/to/candidate/report.json
    python benchmark/compare.py --baseline baseline/report_tiny.json --candidate candidate/report_tiny.json --wer-threshold 1.5
"""

import argparse
import json
import os
import sys
from typing import Dict, Tuple, Optional

from benchmark.metrics import calculate_wer


def load_report(report_path: str) -> Dict:
    """
    Load and parse a JSON benchmark report.
    
    Args:
        report_path: Path to the JSON report file
    
    Returns:
        Dictionary containing the benchmark report
    
    Raises:
        FileNotFoundError: If report file doesn't exist
        json.JSONDecodeError: If JSON is invalid
        ValueError: If report has missing required fields
    """
    if not os.path.exists(report_path):
        raise FileNotFoundError(f"Report file not found: {report_path}")
    
    try:
        with open(report_path, 'r') as f:
            report = json.load(f)
    except json.JSONDecodeError as e:
        raise json.JSONDecodeError(f"Invalid JSON in report: {e.msg}", e.doc, e.pos)
    
    # Validate required fields
    required_fields = ['model', 'audio_duration_sec', 'metrics', 'correctness']
    for field in required_fields:
        if field not in report:
            raise ValueError(f"Report missing required field: {field}")
    
    # Validate metrics fields
    required_metrics = [
        'latency_inference_only_mean',
        'latency_inference_only_stddev',
        'latency_with_model_load_mean',
        'gpu_memory_peak_mb',
        'throughput'
    ]
    for field in required_metrics:
        if field not in report['metrics']:
            raise ValueError(f"Report metrics missing required field: {field}")
    
    # Validate correctness fields
    if 'transcription_text' not in report['correctness']:
        raise ValueError("Report correctness missing required field: transcription_text")
    
    return report


def validate_compatibility(baseline: Dict, candidate: Dict) -> bool:
    """
    Validate that baseline and candidate reports are compatible for comparison.
    
    Args:
        baseline: Baseline report dictionary
        candidate: Candidate report dictionary
    
    Returns:
        True if compatible
    
    Raises:
        ValueError: If reports are not compatible
    """
    # Check model compatibility
    if baseline['model'] != candidate['model']:
        raise ValueError(
            f"Model mismatch: baseline={baseline['model']}, candidate={candidate['model']}"
        )
    
    # Check audio duration compatibility (allow small tolerance)
    tolerance = 0.1  # seconds
    baseline_duration = baseline['audio_duration_sec']
    candidate_duration = candidate['audio_duration_sec']
    
    if abs(baseline_duration - candidate_duration) > tolerance:
        raise ValueError(
            f"Audio duration mismatch: baseline={baseline_duration}s, candidate={candidate_duration}s"
        )
    
    return True


def calculate_improvement(baseline_value: float, candidate_value: float, higher_is_better: bool = False) -> float:
    """
    Calculate improvement percentage between baseline and candidate.
    
    Args:
        baseline_value: Baseline metric value
        candidate_value: Candidate metric value
        higher_is_better: If True, higher values are better (e.g., throughput).
                         If False, lower values are better (e.g., latency).
    
    Returns:
        Improvement percentage. Positive means improvement, negative means regression.
    """
    if baseline_value == 0:
        return 0.0
    
    if higher_is_better:
        # For throughput: improvement = (candidate - baseline) / baseline * 100
        improvement = ((candidate_value - baseline_value) / baseline_value) * 100
    else:
        # For latency/memory: improvement = (baseline - candidate) / baseline * 100
        improvement = ((baseline_value - candidate_value) / baseline_value) * 100
    
    return improvement


def is_significant(improvement_percentage: float, baseline_stddev: float) -> bool:
    """
    Determine if improvement is statistically significant.
    
    Uses the 2-sigma rule: improvement is significant if
    abs(improvement_percentage) > 2 * baseline_stddev
    
    Args:
        improvement_percentage: The calculated improvement percentage
        baseline_stddev: Standard deviation from baseline measurements
    
    Returns:
        True if improvement is statistically significant
    """
    # The 2-sigma rule for significance
    significance_threshold = 2 * baseline_stddev
    return abs(improvement_percentage) > significance_threshold


def format_improvement(percentage: float, significant: bool) -> str:
    """Format improvement percentage with significance indicator."""
    sign = "+" if percentage >= 0 else ""
    significance = " (SIGNIFICANT)" if significant else ""
    return f"{sign}{percentage:.2f}%{significance}"


def compare_benchmarks(baseline_path: str, candidate_path: str, wer_threshold: float = 1.0) -> Tuple[bool, str]:
    """
    Compare baseline and candidate benchmark reports.
    
    Args:
        baseline_path: Path to baseline report JSON
        candidate_path: Path to candidate report JSON
        wer_threshold: WER threshold in percentage (default 1.0%)
    
    Returns:
        Tuple of (overall_pass: bool, output_text: str)
    """
    try:
        # Load reports
        baseline = load_report(baseline_path)
        candidate = load_report(candidate_path)
        
        # Validate compatibility
        validate_compatibility(baseline, candidate)
        
        # Extract metrics
        baseline_metrics = baseline['metrics']
        candidate_metrics = candidate['metrics']
        
        # Calculate improvements
        latency_inf_improvement = calculate_improvement(
            baseline_metrics['latency_inference_only_mean'],
            candidate_metrics['latency_inference_only_mean'],
            higher_is_better=False
        )
        
        latency_load_improvement = calculate_improvement(
            baseline_metrics['latency_with_model_load_mean'],
            candidate_metrics['latency_with_model_load_mean'],
            higher_is_better=False
        )
        
        memory_improvement = calculate_improvement(
            baseline_metrics['gpu_memory_peak_mb'],
            candidate_metrics['gpu_memory_peak_mb'],
            higher_is_better=False
        )
        
        throughput_improvement = calculate_improvement(
            baseline_metrics['throughput'],
            candidate_metrics['throughput'],
            higher_is_better=True
        )
        
        # Check statistical significance
        baseline_stddev = baseline_metrics['latency_inference_only_stddev']
        latency_inf_significant = is_significant(latency_inf_improvement, baseline_stddev)
        latency_load_significant = is_significant(latency_load_improvement, baseline_stddev)
        memory_significant = is_significant(memory_improvement, baseline_stddev)
        throughput_significant = is_significant(throughput_improvement, baseline_stddev)
        
        # Calculate WER
        baseline_text = baseline['correctness']['transcription_text']
        candidate_text = candidate['correctness']['transcription_text']
        
        try:
            wer = calculate_wer(baseline_text, candidate_text)
        except ValueError as e:
            # Handle empty reference text
            if "Reference text cannot be empty" in str(e):
                wer = 0.0  # If both are empty, WER is 0
            else:
                raise
        
        # Determine pass/fail
        correctness_pass = wer <= wer_threshold
        overall_pass = correctness_pass
        
        # Format output
        model_name = baseline['model']
        output_lines = []
        output_lines.append(f"Benchmark Comparison: {model_name} model")
        output_lines.append("=" * 60)
        output_lines.append("")
        output_lines.append("Performance Metrics:")
        output_lines.append(
            f"- Latency (inference): {format_improvement(latency_inf_improvement, latency_inf_significant)}"
        )
        output_lines.append(
            f"- Latency (with load): {format_improvement(latency_load_improvement, latency_load_significant)}"
        )
        output_lines.append(
            f"- GPU Memory: {format_improvement(memory_improvement, memory_significant)}"
        )
        output_lines.append(
            f"- Throughput: {format_improvement(throughput_improvement, throughput_significant)}"
        )
        output_lines.append("")
        output_lines.append("Correctness Validation:")
        pass_fail = "PASS" if correctness_pass else "FAIL"
        output_lines.append(f"- Word Error Rate: {wer:.2f}% ({pass_fail} - threshold {wer_threshold}%)")
        output_lines.append("")
        overall_status = "PASS" if overall_pass else "FAIL"
        output_lines.append(f"Overall: {overall_status}")
        
        output_text = "\n".join(output_lines)
        return overall_pass, output_text
    
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as e:
        error_msg = f"Error: {str(e)}"
        return False, error_msg


def main():
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="Compare baseline and candidate benchmark reports",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic comparison
  python benchmark/compare.py --baseline baseline/report_tiny.json --candidate candidate/report_tiny.json
  
  # With custom WER threshold
  python benchmark/compare.py --baseline baseline/report_tiny.json --candidate candidate/report_tiny.json --wer-threshold 1.5
        """
    )
    
    parser.add_argument(
        '--baseline',
        required=True,
        help='Path to baseline report JSON file'
    )
    
    parser.add_argument(
        '--candidate',
        required=True,
        help='Path to candidate report JSON file'
    )
    
    parser.add_argument(
        '--wer-threshold',
        type=float,
        default=1.0,
        help='WER threshold in percentage (default: 1.0)'
    )
    
    args = parser.parse_args()
    
    # Run comparison
    overall_pass, output_text = compare_benchmarks(
        baseline_path=args.baseline,
        candidate_path=args.candidate,
        wer_threshold=args.wer_threshold
    )
    
    # Print output
    print(output_text)
    
    # Exit with appropriate code
    sys.exit(0 if overall_pass else 1)


if __name__ == "__main__":
    main()
