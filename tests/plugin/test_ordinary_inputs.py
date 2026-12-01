from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture
def ordinary_inputs(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.utils import torch_utils

    from vllm_rlt.worker import input_batch

    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    if not hasattr(input_batch.triton, "next_power_of_2"):
        monkeypatch.setattr(input_batch.triton, "next_power_of_2", _next_power_of_2, raising=False)
    return _ordinary_inputs_fixture()


def _next_power_of_2(size):
    return 1 << (size - 1).bit_length()


def _ordinary_inputs_fixture():
    from vllm_rlt.worker.input_batch import OrdinaryInputBuilder

    buffers = SimpleNamespace(
        max_num_reqs=4,
        device=torch.device("cpu"),
        input_ids=torch.empty(8, dtype=torch.int32),
        positions=torch.empty(8, dtype=torch.long),
        seq_lens=torch.empty(4, dtype=torch.int32),
        query_start_loc=torch.empty(5, dtype=torch.int32),
        is_padding=torch.empty(8, dtype=torch.bool),
    )
    computed = np.array([10, 11, 12, 13], dtype=np.int32)
    requests = SimpleNamespace(
        num_computed_tokens_np=computed,
        num_computed_tokens=SimpleNamespace(gpu=torch.from_numpy(computed)),
        prefill_len=SimpleNamespace(gpu=torch.ones(4, dtype=torch.int32)),
        all_token_ids=SimpleNamespace(gpu=torch.zeros((4, 16), dtype=torch.int32)),
        last_sampled_tokens=torch.zeros(4, dtype=torch.int32),
        next_prefill_tokens=torch.zeros((1, 4), dtype=torch.int32),
    )
    builder = OrdinaryInputBuilder(buffers, requests, object())
    output = SimpleNamespace(has_structured_output_requests=False)
    return builder, output, requests


def _ordinary_state(slots=(3, 1), counts=(1, 1), *, prefill=False, req_ids=("a", "b")):
    return SimpleNamespace(
        req_ids=list(req_ids),
        num_tokens=sum(counts),
        idx_mapping_np=np.asarray(slots, dtype=np.intp),
        num_scheduled_tokens=np.asarray(counts, dtype=np.int32),
        prefill_len_np=np.ones(len(slots), dtype=np.int32),
        num_computed_prefill_tokens_np=np.ones(len(slots), dtype=np.int32),
        is_prefilling_np=np.full(len(slots), prefill),
        has_prefill=prefill,
        decode_graph_eligible=not prefill,
        prefill_runs_as_decode_np=None,
        max_seq_len_np=None,
    )


def test_ordinary_decode_pack_survives_replacement_with_an_in_flight_reader(
    monkeypatch, ordinary_inputs
):
    from vllm_rlt.worker import input_batch

    launches = []

    class PrepareRows:
        def __getitem__(self, grid):
            def launch(indices, offsets, computed, *args):
                launches.append((indices, offsets, computed.clone()))

            return launch

    monkeypatch.setattr(input_batch, "_prepare_rows", PrepareRows())
    builder, output, requests = ordinary_inputs
    narrow = SimpleNamespace(num_tokens=2, num_reqs=2)
    wide = SimpleNamespace(num_tokens=8, num_reqs=4)

    first = builder.prepare(output, _ordinary_state(), narrow)
    requests.num_computed_tokens_np[:] += 5
    reused = builder.prepare(output, _ordinary_state(req_ids=("new-a", "new-b")), wide)
    reordered = builder.prepare(output, _ordinary_state(slots=(1, 3)), narrow)

    assert reused.idx_mapping.data_ptr() == first.idx_mapping.data_ptr()
    assert reused.req_ids == ["new-a", "new-b"]
    assert reused.num_computed_tokens_np.tolist() == [18, 16]
    assert reused.query_start_loc_np.tolist() == [0, 1, 2, 2, 2]
    assert reused.query_start_loc_np.dtype == np.int32
    assert reordered.idx_mapping.data_ptr() != first.idx_mapping.data_ptr()
    assert reordered.idx_mapping.tolist() == [1, 3]
    # Read the first launch's arguments only after replay and replacement.
    assert launches[0][0].tolist() == [3, 1, 0, 0, 0]
    assert launches[0][1].tolist() == [0, 1, 2, 2, 2]
    assert launches[0][0].dtype == launches[0][1].dtype == torch.int64
    assert launches[0][2].tolist() == [10, 11, 12, 13]
    assert launches[1][2].tolist() == [15, 16, 17, 18]
    assert first.idx_mapping.tolist() == [3, 1]
    assert first.query_start_loc_np.tolist() == [0, 1, 2]


@pytest.mark.parametrize("interleave", ["prefill", "positions", "draft", "multiple_tokens"])
def test_ordinary_decode_pack_rebuilds_after_ineligible_inputs(
    monkeypatch, ordinary_inputs, interleave
):
    from vllm_rlt.worker import input_batch

    class PrepareRows:
        def __getitem__(self, grid):
            return lambda *args: None

    monkeypatch.setattr(input_batch, "_prepare_rows", PrepareRows())
    builder, output, _ = ordinary_inputs
    descriptor = SimpleNamespace(num_tokens=4, num_reqs=4)
    ordinary = _ordinary_state()
    first = builder.prepare(output, ordinary, descriptor)
    state = ordinary
    kwargs = {}
    if interleave == "prefill":
        state = _ordinary_state(prefill=True)
    elif interleave == "positions":
        kwargs["positions"] = np.array([2, 5], dtype=np.int32)
    elif interleave == "draft":
        kwargs["draft_inputs"] = (torch.zeros((4, 2), dtype=torch.long), [0, -1])
    else:
        state = _ordinary_state(counts=(2, 1))

    intervening = builder.prepare(output, state, descriptor, **kwargs)
    after = builder.prepare(output, ordinary, descriptor)
    assert (
        len(
            {
                first.idx_mapping.data_ptr(),
                intervening.idx_mapping.data_ptr(),
                after.idx_mapping.data_ptr(),
            }
        )
        == 3
    )
    assert first.idx_mapping.tolist() == after.idx_mapping.tolist() == [3, 1]
    assert after.query_start_loc_np.tolist() == [0, 1, 2, 2, 2]
