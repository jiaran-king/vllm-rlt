"""CUDA serving parity against A′ and explicit Ouro depth receipts."""

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from benchmarks.ouro.alignment import (
    OUTPUT_TOKENS,
    cached_tokens,
    complete,
    diagnostic_prompts,
    gather_completions,
    request_json,
    tokens,
    top_logprobs,
)

pytestmark = pytest.mark.gpu
COMMIT = re.compile(r"rlt commit request=(\S+) position=(\d+) depth=(\d+)")


@pytest.fixture(scope="module")
def ouro_service():
    if "RLT_OURO_URL" not in os.environ:
        pytest.skip(
            "set RLT_OURO_URL, RLT_OURO_TRACE and RLT_OURO_REFERENCE for a live Ouro service"
        )
    endpoint = os.environ["RLT_OURO_URL"]
    reference = json.loads(Path(os.environ["RLT_OURO_REFERENCE"]).read_text())
    if eager_path := os.environ.get("RLT_OURO_EAGER_REFERENCE"):
        reference["eager_prefix"] = json.loads(Path(eager_path).read_text())["prefix"]
    return endpoint, reference, Path(os.environ["RLT_OURO_TRACE"])


def committed_depths(path, response):
    request_id = response["id"] + "-"
    return [
        (int(position), int(depth))
        for request, position, depth in COMMIT.findall(path.read_text())
        if request.startswith(request_id)
    ]


@pytest.mark.parametrize("scenario", diagnostic_prompts())
def test_ouro_full_depth_matches_reference(ouro_service, scenario):
    endpoint, reference, trace = ouro_service
    concurrency, cases = diagnostic_prompts()[scenario]
    responses = gather_completions(
        endpoint,
        cases,
        concurrency,
        logprobs=4,
        return_tokens_as_token_ids=True,
        cache_salt=scenario,
    )
    for row, (case, response, expected) in enumerate(
        zip(cases, responses, reference[scenario], strict=True)
    ):
        length = len(case["prompt"])
        assert len(tokens(response)) == OUTPUT_TOKENS
        # A′ can change its greedy choice when BF16 matmuls use a different batch size.
        # Require an exact native trajectory from one of the observed execution shapes.
        serial = reference["serial"][row] if scenario == "batch" else expected
        alternatives = [expected["tokens"], serial["tokens"]]
        if scenario == "batch":
            alternatives.extend(batch[row] for batch in reference["native_batch_shapes"])
        if scenario == "prefix" and "eager_prefix" in reference:
            alternatives.append(reference["eager_prefix"][row]["tokens"])
        if tokens(response) not in alternatives:
            first = next(
                i
                for i, (actual, target) in enumerate(
                    zip(tokens(response), expected["tokens"], strict=True)
                )
                if actual != target
            )
            pytest.fail(
                f"row {row}, first difference at {first}: A′ {expected['top_logprobs'][first]}, "
                f"RLT {top_logprobs(response)[first]}, A′ serial {serial['top_logprobs'][first]}"
            )
        assert committed_depths(trace, response) == [
            (i, 4) for i in range(length, length + OUTPUT_TOKENS)
        ]
    if scenario == "prefix":
        assert reference[scenario][1]["cached_tokens"] >= 512
        assert cached_tokens(responses[1]) >= 512


def test_ouro_decode_budgets_match_serial_and_trace(ouro_service):
    endpoint, reference, trace = ouro_service
    prompt = diagnostic_prompts()["short"][1][0]["prompt"]
    cases = [{"prompt": prompt, "depth": depth} for depth in (1, 2, 3, None)]
    serial = gather_completions(endpoint, cases, concurrency=1)
    concurrent = gather_completions(endpoint, cases, concurrency=4)
    for case, expected, actual in zip(cases, serial, concurrent, strict=True):
        start = len(case["prompt"])
        depth = case["depth"] or 4
        assert len(tokens(actual)) == OUTPUT_TOKENS
        assert committed_depths(trace, actual) == [(start, 4)] + [
            (i, depth) for i in range(start + 1, start + OUTPUT_TOKENS)
        ]
        alternatives = [tokens(expected)]
        if depth == 4:
            alternatives.extend(reference.get("short_batch", ()))
        assert tokens(actual) in alternatives


def test_ouro_forced_gate_exit_matches_decode_budget(ouro_service):
    endpoint, _, trace = ouro_service
    prompt = diagnostic_prompts()["short"][1][0]["prompt"]
    forced = complete(endpoint, prompt, vllm_xargs={"rlt_min_loops": 2, "rlt_exit_threshold": 0.0})
    assert tokens(forced) == tokens(complete(endpoint, prompt, depth=2))
    assert committed_depths(trace, forced)[1:] == [
        (i, 2) for i in range(len(prompt) + 1, len(prompt) + OUTPUT_TOKENS)
    ]


def test_ouro_prefix_cache_excludes_fixed_budget_decode(ouro_service):
    endpoint, _, trace = ouro_service
    prompt = diagnostic_prompts()["prefix"][1][0]["prompt"]
    options = {"cache_salt": "ouro-fixed-budget-decode"}
    shallow = complete(endpoint, prompt, depth=2, max_tokens=64, **options)
    continuation = prompt + tokens(shallow)
    full = complete(endpoint, continuation, **options)
    assert 512 <= cached_tokens(full) <= len(prompt)
    assert committed_depths(trace, full) == [
        (i, 4) for i in range(len(continuation), len(continuation) + OUTPUT_TOKENS)
    ]


def test_ouro_gate_can_exit_one_row_while_another_continues(ouro_service):
    endpoint, _, trace = ouro_service
    prompt = diagnostic_prompts()["short"][1][0]["prompt"]
    gate = {"rlt_min_loops": 2, "rlt_exit_threshold": 0.0}
    with ThreadPoolExecutor(max_workers=2) as pool:
        forced = pool.submit(complete, endpoint, prompt, vllm_xargs=gate)
        full = pool.submit(complete, endpoint, prompt)
        early = forced.result()
        late = full.result()
    for response, depth in ((early, 2), (late, 4)):
        assert [loop for _, loop in committed_depths(trace, response)] == [4] + [depth] * (
            OUTPUT_TOKENS - 1
        )
        assert tokens(response) == tokens(complete(endpoint, prompt, depth=depth))


def test_ouro_reduced_decode_matches_native_depth(ouro_service):
    endpoint, reference, trace = ouro_service
    if "decode_at_two" not in reference:
        pytest.skip("requires the two-round A′ decode reference")
    prompt = diagnostic_prompts()["short"][1][0]["prompt"]
    actual = complete(endpoint, prompt, depth=2)
    assert tokens(actual) == reference["short"][0]["tokens"][:1] + reference["decode_at_two"]
    assert [depth for _, depth in committed_depths(trace, actual)] == [4] + [2] * (
        OUTPUT_TOKENS - 1
    )


def test_ouro_replays_decode_and_prefill_graphs(ouro_service):
    if os.environ.get("RLT_OURO_REQUIRE_GRAPHS") != "1":
        pytest.skip("requires a traced CUDA Graph server")
    _, _, trace = ouro_service
    log = trace.read_text()
    assert "rlt graph replay mode=FULL op=core tokens=" in log
    assert "rlt graph replay mode=PIECEWISE op=core tokens=" in log


def test_ouro_thinking_chat_uses_checkpoint_template(ouro_service):
    if os.environ.get("RLT_OURO_THINKING") != "1":
        pytest.skip("requires a Thinking checkpoint")
    endpoint, _, _ = ouro_service
    payload = {
        "model": "ouro",
        "messages": [{"role": "user", "content": "What is six times three?"}],
        "temperature": 0,
        "max_completion_tokens": 12,
        "return_token_ids": True,
    }
    plain = request_json(endpoint, "/v1/chat/completions", payload)
    thinking = request_json(
        endpoint,
        "/v1/chat/completions",
        {**payload, "chat_template_kwargs": {"enable_thinking": True}},
    )
    assert thinking["prompt_token_ids"][-2] == 3
    assert thinking["usage"]["prompt_tokens"] == plain["usage"]["prompt_tokens"] + 2
