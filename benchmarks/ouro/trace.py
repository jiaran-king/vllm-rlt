"""Summarize actual loop depths from a traced Ouro serving wave."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

COMMIT = re.compile(r"rlt commit request=(\S+)-0(?:-[^ ]+)? position=(\d+) depth=(\d+)")


def read_commits(lines):
    events = defaultdict(list)
    for line in lines:
        if match := COMMIT.search(line):
            request_id, position, depth = match.groups()
            events[request_id].append((int(position), int(depth)))
    return events


def output_depths(events, request_id, prompt_length, output_length):
    trace = events[request_id]
    if [position for position, _ in trace] != list(
        range(prompt_length, prompt_length + output_length)
    ):
        raise ValueError(f"Incomplete loop trace for {request_id}")
    return [depth for _, depth in trace]


def committed_depths(events, request_id, prompt_length, output_length, decode_budget):
    depths = output_depths(events, request_id, prompt_length, output_length)
    expected = [4] + [decode_budget or 4] * (output_length - 1)
    if output_length and depths != expected:
        raise ValueError(f"Unexpected loop depths for {request_id}")
    return depths


def summarize(wave, events, *, per_token=False):
    first_depths, decode_depths = Counter(), Counter()
    requests = []
    for row in wave["requests"]:
        depths = committed_depths(
            events,
            row["request_id"],
            row["prompt_tokens"],
            len(row["output_token_ids"]),
            row["decode_budget"],
        )
        first_depths.update(depths[:1])
        decode_depths.update(depths[1:])
        if per_token:
            requests.append(
                {
                    "request_id": row["request_id"],
                    "prompt_tokens": row["prompt_tokens"],
                    "decode_budget": row["decode_budget"],
                    "output_token_ids": row["output_token_ids"],
                    "exit_depths": depths,
                }
            )
    decode_tokens = decode_depths.total()
    result = {
        "output_tokens": first_depths.total() + decode_tokens,
        "first_token_depths": dict(first_depths),
        "decode_depths": dict(decode_depths),
        "mean_decode_depth": (
            sum(depth * count for depth, count in decode_depths.items()) / decode_tokens
            if decode_tokens
            else None
        ),
    }
    if per_token:
        result["requests"] = requests
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step_log", type=Path)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("--per-token", action="store_true")
    args = parser.parse_args()
    with args.step_log.open() as log:
        events = read_commits(log)
    for path in sorted(args.receipts.glob("W*.json")):
        receipt = json.loads(path.read_text())
        trace = summarize(receipt["repetitions"][0], events, per_token=args.per_token)
        print(json.dumps({"workload": receipt["workload"], **trace}))


if __name__ == "__main__":
    main()
