"""Record A′ token streams for the Ouro CUDA serving checks."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

SERVED_MODEL = "ouro"
OUTPUT_TOKENS = 12


def request_json(endpoint, path, payload, *, timeout=120):
    request = Request(
        endpoint.rstrip("/") + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def complete(endpoint, prompt, depth=None, *, timeout=120, **options):
    payload = {
        "model": SERVED_MODEL,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": OUTPUT_TOKENS,
        "ignore_eos": True,
        "return_token_ids": True,
        **options,
    }
    if depth is not None:
        payload["vllm_xargs"] = {"rlt_target_loops": depth}
    return request_json(endpoint, "/v1/completions", payload, timeout=timeout)


def gather_completions(endpoint, cases, concurrency, **options):
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        requests = [
            pool.submit(complete, endpoint, case["prompt"], case.get("depth"), **options)
            for case in cases
        ]
        return [request.result() for request in requests]


def diagnostic_prompts():
    """Frozen prompts exercise short, concurrent and split prefill separately."""

    def prompt(index, length):
        base = 1000 + index * 17
        return [base + (position * 13 + index * 7) % 40000 for position in range(length)]

    prefix = prompt(19, 768)
    batch = [{"prompt": prompt(i, 128)} for i in range(1, 5)]
    return {
        "short": (1, [{"prompt": prompt(0, 128)}]),
        "serial": (1, batch),
        "batch": (4, batch),
        "chunked": (1, [{"prompt": prompt(7, 4096)}]),
        "prefix": (1, [{"prompt": prefix + [301, 602]}, {"prompt": prefix + [302, 603]}]),
    }


def tokens(response):
    return response["choices"][0]["token_ids"]


def cached_tokens(response):
    return response["usage"]["prompt_tokens_details"]["cached_tokens"]


def top_logprobs(response):
    return response["choices"][0]["logprobs"]["top_logprobs"]


def short_batch_trajectories(endpoint):
    _, cases = diagnostic_prompts()["short"]
    native = []
    for width in (2, 3, 4, 8):
        # Use the same prompt with cold and warm pages at each request width.
        for _ in range(2):
            native.extend(
                tokens(response)
                for response in gather_completions(
                    endpoint, cases * width, width, cache_salt=f"short-width-{width}"
                )
            )
    return native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoint")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipts = {}
    for name, (concurrency, cases) in diagnostic_prompts().items():
        responses = gather_completions(
            args.endpoint,
            cases,
            concurrency,
            logprobs=4,
            return_tokens_as_token_ids=True,
            cache_salt=name,
        )
        receipts[name] = [
            {"tokens": tokens(response), "top_logprobs": top_logprobs(response)}
            for response in responses
        ]
        if name == "prefix":
            for receipt, response in zip(receipts[name], responses, strict=True):
                receipt["cached_tokens"] = cached_tokens(response)
    _, cases = diagnostic_prompts()["batch"]
    receipts["native_batch_shapes"] = [
        [
            tokens(response)
            for response in gather_completions(
                args.endpoint, cases, size, cache_salt=f"shape-{size}"
            )
        ]
        for size in (2, 3, 4)
    ]
    receipts["short_batch"] = short_batch_trajectories(args.endpoint)
    args.output.write_text(json.dumps(receipts, indent=2) + "\n")


if __name__ == "__main__":
    main()
