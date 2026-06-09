"""
DSPy Demos: Run All
=====================
Runs all demo scripts in sequence and reports results.

Prerequisites: pip install -U dspy
Environment:  OPENAI_API_KEY must be set.
              ANTHROPIC_API_KEY and GOOGLE_API_KEY optional (for multi-provider demos).
"""

import os
import sys
import subprocess
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


DEMOS = [
    ("01_basics_and_signatures.py", "Basics and Signatures"),
    ("02_multi_provider_comparison.py", "Multi-Provider Comparison"),
    ("03_modules_and_composition.py", "Modules and Composition"),
    ("04_rag_pipeline.py", "RAG Pipeline with Evaluation"),
    ("05_agent_and_tools.py", "Agent with Tool Use"),
    ("06_optimization_before_after.py", "Optimization Before/After"),
]


def main():
    demos_dir = os.path.dirname(os.path.abspath(__file__))
    python_exe = sys.executable
    results = []

    print("=" * 70)
    print("  DSPy Demo Suite")
    print("=" * 70)
    print(f"\nPython:    {python_exe}")
    print(f"Directory: {demos_dir}")
    print(f"Demos:     {len(DEMOS)}")

    # Check API keys
    keys = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"]
    print(f"\nAPI Keys:")
    for key in keys:
        status = "SET" if os.environ.get(key) else "NOT SET"
        print(f"  {key}: {status}")

    if not os.environ.get("OPENAI_API_KEY"):
        print("\nERROR: OPENAI_API_KEY is required. Set it and retry.")
        sys.exit(1)

    print(f"\n{'='*70}")
    print(f"  Starting all demos...")
    print(f"{'='*70}")

    total_start = time.time()

    for filename, description in DEMOS:
        filepath = os.path.join(demos_dir, filename)
        if not os.path.exists(filepath):
            print(f"\n  SKIP: {filename} (file not found)")
            results.append((filename, description, "SKIPPED", 0))
            continue

        print(f"\n{'='*70}")
        print(f"  RUNNING: {filename} -- {description}")
        print(f"{'='*70}\n")

        start = time.time()
        try:
            result = subprocess.run(
                [python_exe, filepath],
                capture_output=False,
                timeout=300,  # 5 min timeout per demo
                cwd=demos_dir,
            )
            elapsed = time.time() - start

            if result.returncode == 0:
                status = "PASSED"
            else:
                status = f"FAILED (exit code {result.returncode})"

        except subprocess.TimeoutExpired:
            elapsed = time.time() - start
            status = "TIMEOUT (5 min)"
        except Exception as e:
            elapsed = time.time() - start
            status = f"ERROR: {e}"

        results.append((filename, description, status, elapsed))
        print(f"\n  >> {filename}: {status} ({elapsed:.1f}s)")

    total_elapsed = time.time() - total_start

    # Summary
    print(f"\n\n{'='*70}")
    print(f"  RESULTS SUMMARY")
    print(f"{'='*70}\n")

    print(f"  {'Demo':<42} {'Status':<15} {'Time':>8}")
    print(f"  {'-'*42} {'-'*15} {'-'*8}")

    passed = 0
    for filename, description, status, elapsed in results:
        short_status = status.split("(")[0].strip()
        print(f"  {filename:<42} {short_status:<15} {elapsed:>7.1f}s")
        if "PASSED" in status:
            passed += 1

    print(f"  {'-'*42} {'-'*15} {'-'*8}")
    print(f"  {'TOTAL':<42} {passed}/{len(results)} passed  {total_elapsed:>7.1f}s")

    if passed == len(results):
        print(f"\n  All demos passed successfully!")
    else:
        failed = len(results) - passed
        print(f"\n  {failed} demo(s) had issues. Check output above for details.")

    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
