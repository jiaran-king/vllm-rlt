# Ouro on CUDA

Ouro runs four recurrent passes through shared transformer weights. The CUDA
qualification uses the published BF16 checkpoints on one H20e per run.

| Checkpoint | Revision | Physical layers | Attention and KV heads |
| --- | --- | ---: | ---: |
| [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) | `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` | 24 | 16 |
| [Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B/tree/1ed04250da1a9936042725d302e81c8fa2ab5abd) | `1ed04250da1a9936042725d302e81c8fa2ab5abd` | 48 | 16 |
| [Ouro-1.4B-Thinking](https://huggingface.co/ByteDance/Ouro-1.4B-Thinking/tree/3aaa2224253a92ca45cf2e3d427c360e1ef9c93d) | `3aaa2224253a92ca45cf2e3d427c360e1ef9c93d` | 24 | 16 |
| [Ouro-2.6B-Thinking](https://huggingface.co/ByteDance/Ouro-2.6B-Thinking/tree/f1edd81e7ac41355db670500ceaf204e0f73af68) | `f1edd81e7ac41355db670500ceaf204e0f73af68` | 48 | 16 |

All four checkpoints use 128-dimensional heads, 2,048 hidden dimensions,
5,632 intermediate dimensions and independent KV storage for each pass.
The two Thinking tokenizers use the checkpoint's own chat template.
Set `chat_template_kwargs.enable_thinking` to `true` on a chat request to
include the opening reasoning marker.

## Loop depth

Prefill and the first sampled token use all four passes. A request can set
`vllm_xargs.rlt_target_loops` to 1–4 for subsequent decode tokens. To use
the checkpoint's learned gate, supply `rlt_exit_threshold` and optional
`rlt_min_loops` and `rlt_max_loops` in `vllm_xargs`. The threshold is
applied to the cumulative exit probability across passes. When the
learned gate exits early, the worker writes the current pass's K and V
to the remaining pass caches so a later token can visit them. A fixed
request budget leaves those deeper decode positions unused. Prefix
caching publishes the prompt's full-depth KV.

The CUDA path uses native Triton attention, BF16 GEMM, fused residual
RMSNorm and packed SiLU. Ouro runs Core directly and samples at the
final or exiting pass. The loop worker uses FULL graphs for uniform
decode and PIECEWISE graphs for eligible prefill and mixed batches.
Requests at the same pass can share a forward. Learned-gate decode
keeps a separate batch from prefill so it can use FULL replay. A mixed
batch that needs early-exit KV backfill runs that pass eagerly.

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ouro",
       "messages":[{"role":"user","content":"What is 6 times 3?"}],
       "chat_template_kwargs":{"enable_thinking":true},
       "vllm_xargs":{"rlt_target_loops":3},
       "temperature":0,"max_completion_tokens":256}'
```

## Native reference

Use vLLM 0.35.0rc0 for all arms. [Upstream PR #49786](https://github.com/vllm-project/vllm/pull/49786)
removed the native Ouro registration. Group A′ restores the model from
the [parent source at `a82f1b388fe625038502eaa593690ed055fc4dd1`](https://github.com/vllm-project/vllm/blob/a82f1b388fe625038502eaa593690ed055fc4dd1/vllm/model_executor/models/ouro.py).
The [restoration patch](../../benchmarks/ouro/restore-api.diff) makes
its imports independent of the wheel location and adjusts the rotary
embedding and weight loader calls to the pinned APIs. The installed
reference uses vLLM's native scheduler, worker and operators.

```bash
bash benchmarks/ouro/prepare-reference.sh /path/to/ouro-reference
```

Select `VLLM_PLUGINS=ouro_reference` with the restoration directory
on `PYTHONPATH` and run `vllm serve --model-impl vllm` for A′. Select
`VLLM_PLUGINS=rlt` and run `vllm-rlt serve` for both RLT groups.
Use the same checkpoint and tokenizer snapshot in all three groups.

## Launch settings

Use one allocated CUDA GPU for the entire pair. The pinned wheel selects
breakable graphs through `VLLM_USE_BREAKABLE_CUDAGRAPH`. Apply the
same settings to the native and RLT services, starting each only after
the previous service has exited.

```bash
model_name=Ouro-1.4B
checkpoint="/path/to/checkpoints/$model_name"
results="/path/to/results/$model_name"
mkdir -p "$results"

export VLLM_USE_BREAKABLE_CUDAGRAPH=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_FLASHINFER_SAMPLER=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VLLM_NO_USAGE_STATS=1
kv_bytes=$((104 * 1024 * 1024 * 1024))
graph_config='{
  "mode":0,
  "cudagraph_mode":"FULL_AND_PIECEWISE",
  "prefill_cudagraph_capture_token_sizes":[1,64,128,256,512,1024],
  "decode_cudagraph_capture_request_sizes":[1,2,4,8,16,24,32],
  "max_prefill_cudagraph_capture_tokens":1024,
  "max_decode_cudagraph_capture_requests":32
}'
common=(
  --host 127.0.0.1 --port 8000 --served-model-name ouro --trust-remote-code
  --dtype bfloat16 --generation-config vllm --seed 0
  --attention-backend TRITON_ATTN --compilation-config "$graph_config"
  --enable-chunked-prefill --no-enable-prefix-caching --no-async-scheduling
  --enable-prompt-tokens-details --disable-log-requests
  --max-model-len 8192 --max-num-seqs 32 --max-num-batched-tokens 1024
  --gpu-memory-utilization 0.4 --kv-cache-memory-bytes "$kv_bytes"
  --kernel-config '{"enable_jit_warmup":false,"enable_flashinfer_autotune":false}'
)

# A′
PYTHONPATH="/path/to/ouro-reference${PYTHONPATH:+:$PYTHONPATH}" \
  VLLM_PLUGINS=ouro_reference vllm serve "$checkpoint" --model-impl vllm "${common[@]}"
# B and C, after A′ exits
VLLM_PLUGINS=rlt vllm-rlt serve "$checkpoint" "${common[@]}"
```

The H20e runtime is pinned to vLLM 0.35.0rc0 on the `h20` Slurm
partition. Run at most four jobs at once. Each job requests
`--gres=gpu:1` and uses the GPU assigned by Slurm. Verify its UUID,
effective KV capacity and captured modes from the job logs. Use a
job-owned temporary directory and a shutdown trap that waits for the
service before removing its sockets, temporary storage and attributable
IPC.

The H20e runs use NVIDIA H20-3e, PyTorch 2.14.0+cu132, BF16 weights and
KV, one tensor-parallel rank and the LBNHC KV layout. Each model pass
uses its own attention cache. The 1.4B checkpoints have 96 logical
attention layers and the 2.6B checkpoints have 192.

## Timing protocol

Pair A′, B and C on the same GPU. B runs four passes and C assigns a
mixture of fixed decode budgets per request. The prefill budget stays
at four in every arm. Keep the precision, attention backend, effective
KV capacity, server limits, arrival order and sampling paired. Start
with prefix caching disabled for timing and use a separate warm-prefix
correctness check. The 2.6B W4 C32 client keeps 32 slots even when the
complete working set cannot fit on the GPU.

| Workload | Prompt / output tokens | (concurrency, requests) |
| --- | --- | --- |
| W1 | 128 / 128 | (1, 8), (1, 64) |
| W2 | 128 / 128 | (32, 64) |
| W3 | 4,096 / 128 | (1, 8), (1, 64), (4, 8), (16, 32) |
| W4 | 4,096 / 128 | (32, 64) |
| W5 | 1,024 / 512 | (8, 32), (8, 64) |
| W6 | ShareGPT / 512 | (8, 64), (8, 256) |
| W7 | ShareGPT / 512 | (32, 64), (32, 256) |

The synthetic workloads ignore EOS. W6 and W7 use natural EOS and the
same frozen ShareGPT first turns. W1–W5 use deterministic synthetic
token IDs. Put the four checkpoint snapshots in
the model root using the names in the table. The corpus freezer needs
`ijson==3.6.0` and the same tokenizer package as the pinned wheel.
The frozen tokenized replay manifest has SHA-256
`612743c5c664454e73baf6e367e5133fec6ed81f4a7fb7819b5c0da13fa6fc20`.
[ShareGPT source revision](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/192ab2185289094fc556ec8ce5ce1e8e587154ca)

```bash
python -m benchmarks.ouro.freeze_sharegpt ShareGPT_V3_unfiltered_cleaned_split.json \
  /path/to/checkpoints /path/to/sharegpt-ouro-256.json

python -m benchmarks.ouro.serving http://127.0.0.1:8000 "$checkpoint" "$results/A" \
  --model "$model_name" --corpus /path/to/sharegpt-ouro-256.json
# Run this after replacing A′ with the RLT service.
python -m benchmarks.ouro.serving http://127.0.0.1:8000 "$checkpoint" "$results/C" \
  --model "$model_name" --corpus /path/to/sharegpt-ouro-256.json --decode-budgets 2 3 4 4 \
  --pair-fixed-output "$results/B"
python -m benchmarks.ouro.compare "$results/A" "$results/B" "$results/C" "$results/comparison.json"
```

The timing client refills each occupied concurrency slot when its stream
ends, warms up one request per slot and records three repetitions. It
alternates the B/C arm order by workload.
It measures TTFT up to the first streamed token and TPOT from the first
to the last token divided by the number of token intervals. It retains
all token IDs, arrival timestamps and stop reasons. The comparison tests
the 95% threshold on throughput and on TTFT and TPOT P50 and P95. Group C
must exceed the throughput of each fixed arm. [Performance protocol](../performance.md)

For a separate traced C replay, start the same RLT service with
`--rlt-trace-steps` and capture its output in a log. Repeat C's client
command with a fresh output directory and `--repetitions 1`, omitting
`--pair-fixed-output`.
`benchmarks.ouro.trace` reads the engine log and the traced receipts to
report observed first-token and decode depths. Keep the traced run
outside the timing comparison.

```bash
python -m benchmarks.ouro.trace "$results/rlt-trace.log" "$results/C-traced"
```

## Quality

Freeze separate GSM8K train and test questions with
`benchmarks.ouro.quality prepare`. The task pins GSM8K revision
`740312add88f781978c0658806c59bc2815b9866`. For Thinking checkpoints, pass
`--thinking` to render their own zero-shot Thinking template and score
the final answer after the closing reasoning token. Use the raw
three-example recipe for Base checkpoints. Use the train split to
select a budget policy and the same frozen test questions for B and C.
The permitted change is at most two percentage points per checkpoint.
Recheck the 1.4B 59/87 fixed-depth line separately using `--regression`.
[Accuracy protocol](../accuracy.md)

Run `benchmarks.ouro.quality run` against RLT with step tracing enabled,
then use `benchmarks.ouro.quality score` in the pinned accuracy evaluation
environment. Keep tracing and profiling off during timing.

```bash
# Add --thinking to prepare for either Thinking checkpoint.
python -m benchmarks.ouro.quality prepare "$checkpoint" "$results/gsm8k-test.json" \
  --split test --limit 256 --seed 236
python -m benchmarks.ouro.quality run http://127.0.0.1:8000 "$results/gsm8k-test.json" \
  "$results/rlt-trace.log" "$results/quality-fixed.json" --concurrency 8
python -m benchmarks.ouro.quality run http://127.0.0.1:8000 "$results/gsm8k-test.json" \
  "$results/rlt-trace.log" "$results/quality-mixed.json" --concurrency 8 \
  --decode-budgets 2 3 4 4
python -m benchmarks.ouro.quality score "$checkpoint" "$results/gsm8k-test.json" \
  "$results/quality-fixed.json" "$results/gsm8k-score.json" --candidate "$results/quality-mixed.json"
```
