"""Classification benchmark: predict whether a ticket breaks its SLA.

Same as `uv run clf-benchmark`. The shared code is in src/benchmark.py.
"""

from src.benchmark import CLASSIFICATION, main

if __name__ == "__main__":
    main(CLASSIFICATION)
