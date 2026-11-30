"""Regression benchmark: predict how many hours a ticket takes to resolve.

Same as `uv run reg-benchmark`. The shared code is in src/benchmark.py.
"""

from src.benchmark import REGRESSION, main

if __name__ == "__main__":
    main(REGRESSION)
