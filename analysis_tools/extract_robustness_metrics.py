#!/usr/bin/env python3
"""
Extract and tabulate robustness evaluation metrics from sweep results.

Usage:
    python analysis_tools/extract_robustness_metrics.py <result_dir>

Output: CSV table suitable for paper figures
"""

import os
import sys
import re
import json
from pathlib import Path
from collections import defaultdict

def extract_metrics(log_file):
    """Extract mAP, AMOTA, Recall, IDS from eval log."""
    metrics = {}

    if not os.path.exists(log_file):
        return None

    with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    # Try to find metrics in various formats
    patterns = {
        'mAP': r'mAP\s*:\s*([\d.]+)',
        'AMOTA': r'AMOTA\s*:\s*([\d.]+)',
        'Recall': r'Recall\s*:\s*([\d.]+)',
        'IDS': r'IDS\s*:\s*(\d+)',
    }

    for key, pattern in patterns.items():
        match = re.search(pattern, content, re.IGNORECASE)
        if match:
            val = float(match.group(1))
            metrics[key] = val

    return metrics if metrics else None

def main():
    if len(sys.argv) < 2:
        print("Usage: python extract_robustness_metrics.py <result_dir>")
        sys.exit(1)

    result_dir = Path(sys.argv[1])
    if not result_dir.exists():
        print(f"ERROR: Directory not found: {result_dir}")
        sys.exit(1)

    print(f"Scanning: {result_dir}")
    print()

    # Organize results by noise group
    results = defaultdict(lambda: {'baseline': {}, 'sqsa': {}})

    for log_file in sorted(result_dir.glob('*.log')):
        name = log_file.stem  # e.g., "t02_r10_baseline"

        # Parse: {group}_{method}.log
        if '_baseline.log' in str(log_file):
            group = name.replace('_baseline', '')
            method = 'baseline'
        elif '_sqsa.log' in str(log_file):
            group = name.replace('_sqsa', '')
            method = 'sqsa'
        else:
            continue

        metrics = extract_metrics(str(log_file))
        if metrics:
            results[group][method] = metrics
            print(f"✓ {group:15s} {method:10s}: {metrics}")
        else:
            print(f"✗ {group:15s} {method:10s}: no metrics found")

    print()
    print("=" * 100)
    print("SUMMARY TABLE")
    print("=" * 100)
    print()

    # Print as CSV
    print("Group,Method,mAP,AMOTA,Recall,IDS")
    for group in sorted(results.keys()):
        for method in ['baseline', 'sqsa']:
            m = results[group].get(method, {})
            if m:
                line = [
                    group,
                    method,
                    f"{m.get('mAP', 'N/A'):.4f}" if 'mAP' in m else "N/A",
                    f"{m.get('AMOTA', 'N/A'):.4f}" if 'AMOTA' in m else "N/A",
                    f"{m.get('Recall', 'N/A'):.4f}" if 'Recall' in m else "N/A",
                    f"{m.get('IDS', 'N/A'):.0f}" if 'IDS' in m else "N/A",
                ]
                print(",".join(line))

    print()
    print("Note: If mAP/AMOTA metrics are 'N/A', check log files for format issues.")
    print(f"Full logs: {result_dir}")

if __name__ == '__main__':
    main()
