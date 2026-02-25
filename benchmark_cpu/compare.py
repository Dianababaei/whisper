"""
Comparison script for analyzing performance differences between baseline and candidate CPU benchmarks.

This script:
1. Loads baseline and candidate JSON CPU benchmark reports
2. Validates compatibility (same model, same audio duration)
3. Calculates performance improvements (latency, CPU utilization, memory, throughput)
4. Determines statistical significance using 2-sigma rule
5. Validates correctness via Word Error Rate (WER) calculation
6. Outputs human-readable comparison with pass/fail status

Usage:
    python benchmark_cpu/compare.py --baseline benchmark_cpu/baseline/report_cpu.json --candidate benchmark_cpu/candidate/report_cpu.json
    python benchmark_cpu/compare.py --baseline baseline/report_cpu.json --candidate candidate/report_cpu.json --save-json comparison.json
"""

import argparse
import json
import os
import sys
from typing import Dict, Tuple, Optional

from benchmark_cpu.metrics import calculate_wer


def load_report(report_path: str) -> Dict:
    """
    Load and parse a JSON CPU benchmark report.
    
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
    required_fields = ['model', 'audio_duration_sec', 'metrics', 'correctness', 'hardware']
    for field in required_fields:
        if field not in report:
            raise ValueError(f"Report missing required field: {field}")
    
    # Validate metrics fields
    required_metrics = [
        'latency_inference_only_mean',
        'latency_inference_only_stddev',
        'latency_with_model_load_mean',
        'cpu_utilization_mean',
        'cpu_utilization_stddev',
        'system_memory_peak_mb',
        'throughput'
    ]
    for field in required_metrics:
        if field not in report['metrics']:
            raise ValueError(f"Report metrics missing required field: {field}")
    
    # Validate correctness fields
    if 'transcription_text' not in report['correctness']:
        raise ValueError("Report correctness missing required field: transcription_text")
    
    # Validate hardware fields
    required_hardware = ['cpu_model', 'cpu_cores', 'ram_gb']
    for field in required_hardware:
        if field not in report['hardware']:
            raise ValueError(f"Report hardware missing required field: {field}")
    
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
        higher_is_better: If True, higher values are better (e.g., throughput, CPU utilization).
                         If False, lower values are better (e.g., latency, memory).
    
    Returns:
        Improvement percentage. Positive means improvement, negative means regression.
    """
    if baseline_value == 0:
        return 0.0
    
    if higher_is_better:
        # For throughput/CPU: improvement = (candidate - baseline) / baseline * 100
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


def format_metric_with_stddev(mean: float, stddev: float) -> str:
    """Format metric value with standard deviation."""
    return f"{mean:.1f}±{stddev:.1f}"


def format_metric(value: float) -> str:
    """Format metric value without stddev."""
    return f"{value:.1f}"


def compare_benchmarks(
    baseline_path: str,
    candidate_path: str,
    save_json: Optional[str] = None
) -> Tuple[bool, str]:
    """
    Compare baseline and candidate CPU benchmark reports.
    
    Args:
        baseline_path: Path to baseline report JSON
        candidate_path: Path to candidate report JSON
        save_json: Optional path to save comparison results as JSON
    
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
        baseline_hardware = baseline['hardware']
        candidate_hardware = candidate['hardware']
        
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
        
        cpu_util_improvement = calculate_improvement(
            baseline_metrics['cpu_utilization_mean'],
            candidate_metrics['cpu_utilization_mean'],
            higher_is_better=True
        )
        
        memory_improvement = calculate_improvement(
            baseline_metrics['system_memory_peak_mb'],
            candidate_metrics['system_memory_peak_mb'],
            higher_is_better=False
        )
        
        throughput_improvement = calculate_improvement(
            baseline_metrics['throughput'],
            candidate_metrics['throughput'],
            higher_is_better=True
        )
        
        # Check statistical significance (use latency stddev for all metrics)
        baseline_stddev = baseline_metrics['latency_inference_only_stddev']
        latency_inf_significant = is_significant(latency_inf_improvement, baseline_stddev)
        latency_load_significant = is_significant(latency_load_improvement, baseline_stddev)
        cpu_util_stddev = baseline_metrics['cpu_utilization_stddev']
        cpu_util_significant = is_significant(cpu_util_improvement, cpu_util_stddev)
        memory_significant = is_significant(memory_improvement, baseline_stddev)
        throughput_significant = is_significant(throughput_improvement, baseline_stddev)
        
        # Calculate WER
        baseline_text = baseline['correctness']['transcription_text']
        candidate_text = candidate['correctness']['transcription_text']
        
        try:
            baseline_wer = calculate_wer(baseline_text, baseline_text)
            candidate_wer = calculate_wer(baseline_text, candidate_text)
        except ValueError as e:
            # Handle empty reference text
            if "Reference text cannot be empty" in str(e):
                baseline_wer = 0.0
                candidate_wer = 0.0
            else:
                raise
        
        # Determine if WER degraded (candidate should not be worse than baseline)
        wer_degraded = candidate_wer > baseline_wer
        
        # Determine pass/fail/info
        # Count significant improvements and regressions
        significant_improvements = sum([
            latency_inf_improvement > 0 and latency_inf_significant,
            latency_load_improvement > 0 and latency_load_significant,
            cpu_util_improvement > 0 and cpu_util_significant,
            memory_improvement > 0 and memory_significant,
            throughput_improvement > 0 and throughput_significant,
        ])
        
        significant_regressions = sum([
            latency_inf_improvement < 0 and latency_inf_significant,
            latency_load_improvement < 0 and latency_load_significant,
            cpu_util_improvement < 0 and cpu_util_significant,
            memory_improvement < 0 and memory_significant,
            throughput_improvement < 0 and throughput_significant,
        ])
        
        if significant_regressions > 0 or wer_degraded:
            overall_pass = False
            overall_status = "FAIL"
        elif significant_improvements > 0 and not wer_degraded:
            overall_pass = True
            overall_status = "PASS"
        else:
            overall_pass = True
            overall_status = "INFO"
        
        # Format output
        model_name = baseline['model']
        cpu_model = baseline_hardware['cpu_model']
        cpu_cores = baseline_hardware['cpu_cores']
        ram_gb = baseline_hardware['ram_gb']
        
        output_lines = []
        output_lines.append("CPU Benchmark Comparison")
        output_lines.append("=" * 90)
        output_lines.append(f"Baseline: {cpu_model}, {cpu_cores} cores, {ram_gb:.1f}GB RAM")
        output_lines.append(f"Candidate: {candidate_hardware['cpu_model']}, {candidate_hardware['cpu_cores']} cores, {candidate_hardware['ram_gb']:.1f}GB RAM")
        output_lines.append("")
        output_lines.append(f"{'Metric':<30} {'Baseline':<15} {'Candidate':<15} {'Improvement':<15} {'Significant?':<15}")
        output_lines.append("-" * 90)
        
        # Latency (inference only)
        baseline_lat = format_metric_with_stddev(
            baseline_metrics['latency_inference_only_mean'],
            baseline_metrics['latency_inference_only_stddev']
        )
        candidate_lat = format_metric(candidate_metrics['latency_inference_only_mean'])
        sig_indicator = "YES ✓" if latency_inf_significant else "NO"
        output_lines.append(
            f"{'Inference Latency (s)':<30} {baseline_lat:<15} {candidate_lat:<15} "
            f"{latency_inf_improvement:+.1f}%{'':<6} {sig_indicator:<15}"
        )
        
        # Latency (with model load)
        baseline_lat_load = format_metric_with_stddev(
            baseline_metrics['latency_with_model_load_mean'],
            baseline_metrics['latency_inference_only_stddev']
        )
        candidate_lat_load = format_metric(candidate_metrics['latency_with_model_load_mean'])
        sig_indicator = "YES ✓" if latency_load_significant else "NO"
        output_lines.append(
            f"{'Latency w/ Load (s)':<30} {baseline_lat_load:<15} {candidate_lat_load:<15} "
            f"{latency_load_improvement:+.1f}%{'':<6} {sig_indicator:<15}"
        )
        
        # CPU Utilization
        baseline_cpu = format_metric_with_stddev(
            baseline_metrics['cpu_utilization_mean'],
            baseline_metrics['cpu_utilization_stddev']
        )
        candidate_cpu = format_metric(candidate_metrics['cpu_utilization_mean'])
        sig_indicator = "YES ✓" if cpu_util_significant else "NO"
        output_lines.append(
            f"{'CPU Utilization (%)':<30} {baseline_cpu:<15} {candidate_cpu:<15} "
            f"{cpu_util_improvement:+.1f}%{'':<6} {sig_indicator:<15}"
        )
        
        # Memory
        baseline_mem = format_metric(baseline_metrics['system_memory_peak_mb'])
        candidate_mem = format_metric(candidate_metrics['system_memory_peak_mb'])
        sig_indicator = "YES ✓" if memory_significant else "NO"
        output_lines.append(
            f"{'Peak Memory (MB)':<30} {baseline_mem:<15} {candidate_mem:<15} "
            f"{memory_improvement:+.1f}%{'':<6} {sig_indicator:<15}"
        )
        
        # Throughput
        baseline_tput = format_metric(baseline_metrics['throughput'])
        candidate_tput = format_metric(candidate_metrics['throughput'])
        sig_indicator = "YES ✓" if throughput_significant else "NO"
        output_lines.append(
            f"{'Throughput (RTF)':<30} {baseline_tput:<15} {candidate_tput:<15} "
            f"{throughput_improvement:+.1f}%{'':<6} {sig_indicator:<15}"
        )
        
        output_lines.append("")
        
        # WER comparison
        wer_status = "PASS ✓" if not wer_degraded else "FAIL ✗"
        output_lines.append(
            f"WER: {baseline_wer:.2f} (baseline) vs {candidate_wer:.2f} (candidate) - {wer_status}"
        )
        output_lines.append("")
        
        # Overall verdict
        if overall_status == "PASS":
            verdict_msg = "PASS - Significant improvements detected with no accuracy regression"
            verdict_symbol = "✓"
        elif overall_status == "FAIL":
            verdict_msg = "FAIL - Regressions or accuracy degradation detected"
            verdict_symbol = "✗"
        else:
            verdict_msg = "INFO - No significant changes detected"
            verdict_symbol = "ℹ"
        
        output_lines.append(f"Overall: {overall_status} {verdict_symbol} - {verdict_msg}")
        
        output_text = "\n".join(output_lines)
        
        # Optionally save JSON
        if save_json:
            comparison_result = {
                "model": model_name,
                "baseline": {
                    "cpu_model": cpu_model,
                    "cpu_cores": cpu_cores,
                    "ram_gb": ram_gb,
                },
                "candidate": {
                    "cpu_model": candidate_hardware['cpu_model'],
                    "cpu_cores": candidate_hardware['cpu_cores'],
                    "ram_gb": candidate_hardware['ram_gb'],
                },
                "improvements": {
                    "latency_inference_only_pct": round(latency_inf_improvement, 2),
                    "latency_inference_only_significant": latency_inf_significant,
                    "latency_with_load_pct": round(latency_load_improvement, 2),
                    "latency_with_load_significant": latency_load_significant,
                    "cpu_utilization_pct": round(cpu_util_improvement, 2),
                    "cpu_utilization_significant": cpu_util_significant,
                    "memory_pct": round(memory_improvement, 2),
                    "memory_significant": memory_significant,
                    "throughput_pct": round(throughput_improvement, 2),
                    "throughput_significant": throughput_significant,
                },
                "correctness": {
                    "baseline_wer": round(baseline_wer, 4),
                    "candidate_wer": round(candidate_wer, 4),
                    "wer_degraded": wer_degraded,
                },
                "verdict": overall_status,
            }
            
            try:
                with open(save_json, 'w') as f:
                    json.dump(comparison_result, f, indent=2)
                output_text += f"\n\nComparison results saved to {save_json}"
            except IOError as e:
                output_text += f"\n\nWarning: Could not save JSON to {save_json}: {e}"
        
        return overall_pass, output_text
    
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as e:
        error_msg = f"Error: {str(e)}"
        return False, error_msg


def main():
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="Compare baseline and candidate CPU benchmark reports",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic comparison
  python benchmark_cpu/compare.py --baseline benchmark_cpu/baseline/report_cpu.json --candidate benchmark_cpu/candidate/report_cpu.json
  
  # With JSON output
  python benchmark_cpu/compare.py --baseline baseline/report_cpu.json --candidate candidate/report_cpu.json --save-json comparison.json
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
        '--save-json',
        default=None,
        help='Optional path to save comparison results as JSON'
    )
    
    args = parser.parse_args()
    
    # Run comparison
    overall_pass, output_text = compare_benchmarks(
        baseline_path=args.baseline,
        candidate_path=args.candidate,
        save_json=args.save_json
    )
    
    # Print output
    print(output_text)
    
    # Exit with appropriate code
    sys.exit(0 if overall_pass else 1)


if __name__ == "__main__":
    main()
