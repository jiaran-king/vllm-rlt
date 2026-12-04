"""Run a closed-loop Ouro workload against an already started server."""

import argparse
import asyncio
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import aiohttp
import numpy as np

from benchmarks.ouro.alignment import SERVED_MODEL


@dataclass(frozen=True)
class Workload:
    name: str
    prompt_tokens: int | None
    output_tokens: int
    concurrency: int
    requests: int

    @property
    def key(self):
        return f"{self.name}-c{self.concurrency}-n{self.requests}"


WORKLOADS = (
    Workload("W1", 128, 128, 1, 8),
    Workload("W1", 128, 128, 1, 64),
    Workload("W2", 128, 128, 32, 64),
    Workload("W3", 4096, 128, 1, 8),
    Workload("W3", 4096, 128, 1, 64),
    Workload("W3", 4096, 128, 4, 8),
    Workload("W3", 4096, 128, 16, 32),
    Workload("W4", 4096, 128, 32, 64),
    Workload("W5", 1024, 512, 8, 32),
    Workload("W5", 1024, 512, 8, 64),
    Workload("W6", None, 512, 8, 64),
    Workload("W6", None, 512, 8, 256),
    Workload("W7", None, 512, 32, 64),
    Workload("W7", None, 512, 32, 256),
)
KV_PRESSURE_METRICS = (
    "vllm:num_preemptions_total",
    "vllm:request_num_preemptions_sum",
    "vllm:request_queue_time_seconds_sum",
    "vllm:request_prefill_time_seconds_sum",
)


def prompts(workload, model, corpus, vocab_size):
    if workload.prompt_tokens is None:
        rows = corpus["requests"][: workload.requests]
        if len(rows) != workload.requests:
            raise ValueError(f"{workload.key} requires {workload.requests} ShareGPT requests")
        return [row["token_ids"][model] for row in rows]
    generator = random.Random(f"236/{workload.key}")
    return [
        [generator.randrange(256, vocab_size) for _ in range(workload.prompt_tokens)]
        for _ in range(workload.requests)
    ]


async def complete_stream(
    session, prompt, *, max_tokens, ignore_eos, depth, served_model, loop_args=None
):
    body = {
        "model": served_model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": ignore_eos,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    if depth is not None:
        body["vllm_xargs"] = {"rlt_target_loops": depth}
    elif loop_args is not None:
        body["vllm_xargs"] = loop_args

    ids, arrivals = [], []
    request_id, finish, usage = None, None, None
    start = time.perf_counter()
    async with session.post("/v1/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            request_id = event["id"]
            if event["choices"]:
                choice = event["choices"][0]
                delta = choice.get("token_ids") or []
                if delta:
                    arrivals.extend([time.perf_counter() - start] * len(delta))
                    ids.extend(delta)
                finish = choice["finish_reason"]
            if event.get("usage") is not None:
                usage = event["usage"]
    if not ids or not finish or usage is None or usage["completion_tokens"] != len(ids):
        raise RuntimeError(f"Incomplete token stream for {request_id}")
    if usage["prompt_tokens"] != len(prompt):
        raise RuntimeError(f"{request_id} did not use the frozen input length")
    if ignore_eos and len(ids) != max_tokens:
        raise RuntimeError(f"{request_id} returned {len(ids)} tokens, expected {max_tokens}")
    return {
        "request_id": request_id,
        "prompt_tokens": usage["prompt_tokens"],
        "output_token_ids": ids,
        "arrival_seconds": arrivals,
        "finish_reason": finish,
        "decode_budget": depth,
    }


async def wave(endpoint, inputs, budgets, workload, served_model, *, loop_args=None):
    slots = asyncio.Semaphore(workload.concurrency)
    start = time.perf_counter()
    async with aiohttp.ClientSession(
        base_url=endpoint, timeout=aiohttp.ClientTimeout(total=600)
    ) as session:

        async def send(prompt, depth):
            async with slots:
                return await complete_stream(
                    session,
                    prompt,
                    max_tokens=workload.output_tokens,
                    ignore_eos=workload.prompt_tokens is not None,
                    depth=depth,
                    served_model=served_model,
                    loop_args=loop_args,
                )

        async with asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(send(prompt, depth))
                for prompt, depth in zip(inputs, budgets, strict=True)
            ]
    rows = [task.result() for task in tasks]
    wall = time.perf_counter() - start
    arrivals = [row["arrival_seconds"] for row in rows]
    output_tokens = sum(len(row) for row in arrivals)
    tpot = [(row[-1] - row[0]) / (len(row) - 1) for row in arrivals if len(row) > 1]
    intervals = [later - earlier for row in arrivals for earlier, later in zip(row, row[1:])]

    def percentiles(values):
        return {
            str(p): float(np.percentile(values, p) * 1000) if values else None for p in (50, 95)
        }

    return {
        "wall_s": wall,
        "output_tokens": output_tokens,
        "tok_s": output_tokens / wall,
        "req_s": len(rows) / wall,
        "ttft_ms": percentiles([row[0] for row in arrivals]),
        "tpot_ms": percentiles(tpot),
        "itl_ms": percentiles(intervals),
        "requests": rows,
    }


def summarize(waves):
    result = {key: median(row[key] for row in waves) for key in ("tok_s", "req_s", "output_tokens")}
    for key in ("ttft_ms", "tpot_ms", "itl_ms"):
        for percentile in ("50", "95"):
            values = [row[key][percentile] for row in waves]
            result[f"{key}_{percentile}"] = None if None in values else median(values)
    return result


async def kv_pressure_metrics(endpoint):
    async with (
        aiohttp.ClientSession(
            base_url=endpoint, timeout=aiohttp.ClientTimeout(total=10)
        ) as session,
        session.get("/metrics") as response,
    ):
        response.raise_for_status()
        lines = (await response.text()).splitlines()
    metrics = {}
    for line in lines:
        if not line or line.startswith("#"):
            continue
        fields = line.split(maxsplit=1)
        name = fields[0].split("{", 1)[0]
        if name in KV_PRESSURE_METRICS:
            metrics[name] = metrics.get(name, 0.0) + float(fields[1].split()[0])
    return metrics


async def measure(
    endpoint, workload, inputs, budgets, repetitions, served_model=SERVED_MODEL, *, loop_args=None
):
    warmup = await wave(
        endpoint,
        inputs[: workload.concurrency],
        budgets[: workload.concurrency],
        workload,
        served_model,
        loop_args=loop_args,
    )
    waves = []
    for _ in range(repetitions):
        before = await kv_pressure_metrics(endpoint) if workload.name == "W4" else {}
        record = await wave(endpoint, inputs, budgets, workload, served_model, loop_args=loop_args)
        if workload.name == "W4":
            after = await kv_pressure_metrics(endpoint)
            record["kv_pressure_deltas"] = {
                name: value - before.get(name, 0.0) for name, value in after.items()
            }
        waves.append(record)
    return {
        "workload": workload.key,
        "warmup": warmup,
        "repetitions": waves,
        "median": summarize(waves),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoint")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", required=True, help="Key in the frozen ShareGPT manifest")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--workload", choices=[case.key for case in WORKLOADS], action="append")
    parser.add_argument("--served-model", default=SERVED_MODEL)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--decode-budgets", nargs="+", type=int, choices=range(1, 5))
    parser.add_argument(
        "--pair-fixed-output",
        type=Path,
        help="Also measure fixed depth and alternate arm order by workload",
    )
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    arms = [(args.output, args.decode_budgets or [None])]
    if args.pair_fixed_output is not None:
        if not args.decode_budgets or args.pair_fixed_output.resolve() == args.output.resolve():
            parser.error("--pair-fixed-output requires decode budgets and a separate directory")
        arms.insert(0, (args.pair_fixed_output, [None]))
    corpus = json.loads(args.corpus.read_text())
    vocab_size = json.loads((args.checkpoint / "config.json").read_text())["vocab_size"]
    for directory, _ in arms:
        directory.mkdir(parents=True, exist_ok=True)
    for index, workload in enumerate(WORKLOADS):
        if args.workload and workload.key not in args.workload:
            continue
        inputs = prompts(workload, args.model, corpus, vocab_size)
        order = reversed(arms) if index % 2 else arms
        for directory, pattern in order:
            budgets = [pattern[i % len(pattern)] for i in range(workload.requests)]
            receipt = asyncio.run(
                measure(
                    args.endpoint, workload, inputs, budgets, args.repetitions, args.served_model
                )
            )
            with (directory / f"{workload.key}.json").open("x") as stream:
                json.dump(receipt, stream)
                stream.write("\n")
            print(directory.name, workload.key, receipt["median"], flush=True)


if __name__ == "__main__":
    main()
