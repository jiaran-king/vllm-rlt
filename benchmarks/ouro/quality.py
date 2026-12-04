"""Prepare, generate and score paired GSM8K examples for Ouro."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from benchmarks.gsm8k import (
    DEFAULT_CASE,
    PROMPT_RAW,
    PROMPT_THINKING,
    build_records,
    depth_summary,
    make_task,
    score,
    score_thinking,
    thinking_close_id,
    write_json,
)
from benchmarks.ouro.alignment import complete, tokens
from benchmarks.ouro.trace import committed_depths, output_depths, read_commits


def prepare(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    task = make_task(split=args.split)
    ids = json.loads(DEFAULT_CASE.read_text())["source_ids"] if args.regression else None
    mode = PROMPT_THINKING if args.thinking else PROMPT_RAW
    max_new_tokens = 2048 if args.thinking else 1024
    records, selection = build_records(
        task,
        tokenizer,
        split=args.split,
        limit=args.limit,
        seed=args.seed,
        doc_ids=ids,
        prompt_mode=mode,
        max_new_tokens=max_new_tokens,
        max_length=8192 if args.thinking else 2048,
    )
    write_json(
        args.output,
        {
            "records": records,
            "selection": selection,
            "task_config": task.dump_config(),
            "prompt_mode": mode,
            "max_new_tokens": max_new_tokens,
        },
    )


def generate(args):
    protocol = json.loads(args.protocol.read_text())
    work = protocol["records"]
    pattern = args.decode_budgets or [None]
    gate = {}
    if args.exit_threshold is not None:
        gate = {
            "rlt_exit_threshold": args.exit_threshold,
            "rlt_min_loops": args.min_loops,
            "rlt_max_loops": args.max_loops,
        }
    options = {"vllm_xargs": gate} if gate else {}
    with args.step_log.open() as log, ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        log.seek(0, 2)

        def send(i, row):
            depth = pattern[i % len(pattern)]
            result = complete(
                args.endpoint,
                row["prompt_ids"],
                depth=depth,
                timeout=600,
                max_tokens=protocol["max_new_tokens"],
                ignore_eos=False,
                include_stop_str_in_output=True,
                stop=row["generation_kwargs"]["until"],
                **options,
            )
            return {
                "id": row["id"],
                "decode_budget": depth,
                "request_id": result["id"],
                "token_ids": tokens(result),
                "finish_reason": result["choices"][0]["finish_reason"],
            }

        rows = list(pool.map(send, range(len(work)), work))
        events = read_commits(log)
    for supplied, observed in zip(work, rows, strict=True):
        trace = (
            events,
            observed["request_id"],
            len(supplied["prompt_ids"]),
            len(observed["token_ids"]),
        )
        if gate:
            depths = output_depths(*trace)
            if depths and (
                depths[0] != 4 or any(not args.min_loops <= d <= args.max_loops for d in depths[1:])
            ):
                raise ValueError(f"Unexpected learned-gate depths for {observed['request_id']}")
            observed["exit_depths"] = depths
            observed["learned_gate"] = gate
        else:
            observed["exit_depths"] = committed_depths(*trace, observed["decode_budget"])
    write_json(args.output, rows)


def summarize(args):
    from transformers import AutoTokenizer

    from benchmarks.gsm8k_backends import postprocess_generated_text

    protocol = json.loads(args.protocol.read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    thinking = protocol["prompt_mode"] == PROMPT_THINKING
    close_id = thinking_close_id(tokenizer) if thinking else None
    task = None if thinking else make_task(protocol["task_config"])

    def group(path):
        observed = json.loads(path.read_text())
        for row, result in zip(protocol["records"], observed, strict=True):
            if row["id"] != result["id"]:
                raise ValueError("The recorded questions do not match the frozen protocol")
            ids = result["token_ids"]
            if thinking:
                evaluation = score_thinking(row, ids, tokenizer, close_id)
            else:
                text = tokenizer.decode(ids, skip_special_tokens=True)
                stops = row["generation_kwargs"]["until"] + [tokenizer.eos_token]
                evaluation = score(
                    task, row, postprocess_generated_text(text, stop=stops, think_end_token=None)
                )
            result.update(evaluation)
        return {
            "correct": sum(row["correct"] for row in observed),
            "total": len(observed),
            "unparseable": sum(row["unparseable"] for row in observed),
            "unclosed": sum(not row["has_closing"] for row in observed) if thinking else None,
            "length_limited": sum(row["finish_reason"] == "length" for row in observed),
            "mean_output_tokens": mean(len(row["token_ids"]) for row in observed),
            "depth": depth_summary(observed),
            "rows": observed,
        }

    baseline = group(args.fixed)
    result = {"fixed": baseline, "candidates": {}}
    for candidate in args.candidate:
        evaluated = group(candidate)
        delta = 100 * (evaluated["correct"] - baseline["correct"]) / baseline["total"]
        evaluated.update(delta_pp=delta, passes=delta >= -2)
        result["candidates"][candidate.stem] = evaluated
    write_json(args.output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    freeze = modes.add_parser("prepare")
    freeze.set_defaults(func=prepare)
    freeze.add_argument("checkpoint", type=Path)
    freeze.add_argument("output", type=Path)
    freeze.add_argument("--split", choices=("train", "test"), default="test")
    freeze.add_argument("--limit", type=int, default=256)
    freeze.add_argument("--seed", type=int, default=236)
    prompt = freeze.add_mutually_exclusive_group()
    prompt.add_argument("--thinking", action="store_true")
    prompt.add_argument("--regression", action="store_true")
    invoke = modes.add_parser("run")
    invoke.set_defaults(func=generate)
    invoke.add_argument("endpoint")
    invoke.add_argument("protocol", type=Path)
    invoke.add_argument("step_log", type=Path)
    invoke.add_argument("output", type=Path)
    invoke.add_argument("--concurrency", type=int, default=1)
    policy = invoke.add_mutually_exclusive_group()
    policy.add_argument("--decode-budgets", nargs="+", type=int, choices=range(1, 5))
    policy.add_argument("--exit-threshold", type=float)
    invoke.add_argument("--min-loops", type=int, choices=range(1, 5), default=1)
    invoke.add_argument("--max-loops", type=int, choices=range(1, 5), default=4)
    reduce = modes.add_parser("score")
    reduce.set_defaults(func=summarize)
    reduce.add_argument("checkpoint", type=Path)
    reduce.add_argument("protocol", type=Path)
    reduce.add_argument("fixed", type=Path)
    reduce.add_argument("output", type=Path)
    reduce.add_argument("--candidate", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.func is prepare and args.regression and args.split != "test":
        parser.error("The 87-question regression uses the test split")
    if args.func is generate and args.exit_threshold is not None:
        if not 0 <= args.exit_threshold <= 1 or args.min_loops > args.max_loops:
            parser.error(
                "The learned gate requires a threshold in [0, 1] and min-loops <= max-loops"
            )
    args.func(args)


if __name__ == "__main__":
    main()
