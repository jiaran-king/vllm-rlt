"""Compare paired Ouro W1–W7 timing receipts."""

import argparse
import json
from pathlib import Path

from benchmarks.ouro.serving import WORKLOADS


def compare(arm_paths):
    rows = {}
    for workload in WORKLOADS:
        results = {}
        for arm, path in arm_paths.items():
            record = json.loads((path / f"{workload.key}.json").read_text())
            waves = record["repetitions"]
            if len(waves) < 3 or any(len(wave["requests"]) != workload.requests for wave in waves):
                raise ValueError(f"{arm} {workload.key} has incomplete measurements")
            results[arm] = record["median"]
        native, fixed, dynamic = (results[arm] for arm in ("A", "B", "C"))
        ratios = {"throughput": fixed["tok_s"] / native["tok_s"]}
        for key in ("ttft_ms_50", "ttft_ms_95", "tpot_ms_50", "tpot_ms_95"):
            ratios[key] = native[key] / fixed[key] if native[key] and fixed[key] else None
        rows[workload.key] = {
            "medians": results,
            "fixed_ratios": ratios,
            "fixed_passes": all(ratio is not None and ratio >= 0.95 for ratio in ratios.values()),
            "dynamic_passes": dynamic["tok_s"] > max(native["tok_s"], fixed["tok_s"]),
        }
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("dynamic", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = compare({"A": args.native, "B": args.fixed, "C": args.dynamic})
    with args.output.open("x") as stream:
        json.dump(rows, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
