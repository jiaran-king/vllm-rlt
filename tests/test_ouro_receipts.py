import json
from argparse import Namespace

import pytest

from benchmarks.ouro import quality
from benchmarks.ouro.trace import output_depths, summarize


def test_traced_wave_records_each_token_when_requested():
    row = {
        "request_id": "one",
        "prompt_tokens": 128,
        "decode_budget": 2,
        "output_token_ids": [48, 71, 90],
    }
    events = {"one": [(128, 4), (129, 2), (130, 2)]}
    result = summarize({"requests": [row]}, events, per_token=True)
    assert result["requests"] == [{**row, "exit_depths": [4, 2, 2]}]
    assert result["decode_depths"] == {2: 2}
    with pytest.raises(ValueError, match="Incomplete loop trace"):
        output_depths({"one": events["one"][:-1]}, "one", 128, 3)


def test_quality_keeps_observed_learned_exit_depths(tmp_path, monkeypatch):
    protocol = tmp_path / "protocol.json"
    protocol.write_text(
        json.dumps(
            {
                "max_new_tokens": 3,
                "records": [{"id": 28, "prompt_ids": [17, 31], "generation_kwargs": {"until": []}}],
            }
        )
    )
    output = tmp_path / "observed.json"
    log = tmp_path / "engine.log"
    log.touch()

    def complete(endpoint, prompt, depth, **kwargs):
        assert depth is None
        assert kwargs["vllm_xargs"] == {
            "rlt_exit_threshold": 0.2,
            "rlt_min_loops": 2,
            "rlt_max_loops": 4,
        }
        with log.open("a") as stream:
            for position, actual in enumerate((4, 3, 2), start=2):
                stream.write(f"rlt commit request=cmpl-one-0 position={position} depth={actual}\n")
        return {
            "id": "cmpl-one",
            "choices": [{"token_ids": [12, 23, 34], "finish_reason": "length"}],
        }

    monkeypatch.setattr(quality, "complete", complete)
    quality.generate(
        Namespace(
            endpoint="http://localhost:8000",
            protocol=protocol,
            step_log=log,
            output=output,
            concurrency=1,
            decode_budgets=None,
            exit_threshold=0.2,
            min_loops=2,
            max_loops=4,
        )
    )
    (result,) = json.loads(output.read_text())
    assert result["token_ids"] == [12, 23, 34]
    assert result["exit_depths"] == [4, 3, 2]
