# vLLM-RLT

<img src="docs/assets/vllm-rlt-logo.png" alt="vLLM-RLT" width="360">

vLLM-RLT is a vLLM plugin for loop-level continuous batching in recurrent
language models. The plugin adds an operation-level scheduler and an MRv2
worker, using vLLM for serving, execution, and KV block allocation.

The first adapters are Inkling-2-Mini VarLoop and Ouro-1.4B. Inkling supports
request-level decode depth. Ouro uses its learned gate to exit on each decode
token and backfills the skipped KV depths.

## Install

Install CUDA-enabled vLLM at Git revision
`3146a9df41403b8fc30234259444d205974982dd` in a Python 3.11–3.14
environment. With that environment active, install the plugin:

```bash
python -m pip install --no-deps -e .
```

## Serve Inkling-2-Mini VarLoop

The project CLI uses the vLLM serve parser and selects the RLT worker and
scheduler. It also exposes RLT launch flags under `serve --help=all`.

```bash
vllm-rlt serve /path/to/inkling-varloop \
  --served-model-name inkling --language-model-only
```

The equivalent upstream entry point is:

```bash
VLLM_PLUGINS=rlt vllm serve /path/to/inkling-varloop \
  --served-model-name inkling \
  --language-model-only --enforce-eager --generation-config vllm \
  --async-scheduling \
  --scheduler-cls vllm_rlt.core.async_scheduler.LoopAsyncScheduler \
  --worker-cls vllm_rlt.worker.loop_worker.LoopWorker
```

```bash
curl http://localhost:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling","prompt":"The capital of France is","max_tokens":16,
       "temperature":0,"vllm_xargs":{"rlt_target_loops":1}}'
```

Inkling runs a full-depth prompt and first output token. The example sets each
subsequent decode token to one loop. Omit `rlt_target_loops` to use the
checkpoint's depth, which is three for Inkling-2-Mini VarLoop.

For synchronous execution, use `--no-async-scheduling` and
`--scheduler-cls vllm_rlt.core.loop_scheduler.LoopScheduler`. The verified
runtime configuration uses one data-parallel and one pipeline-parallel rank.

## Single-GPU H20-3e serving presets

### Inkling-2-Mini VarLoop

Use lockstep for general variable-depth traffic. It finishes the ready CORE
passes for a decode token before opening the next token boundary. The measured
H20 configuration uses async scheduling, 64 request slots, a 1,024-token batch
budget and separate FULL decode and PIECEWISE prefill graphs.

```bash
export VLLM_PLUGINS=rlt VLLM_USE_BREAKABLE_CUDAGRAPH=1
INKLING_CC='{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE","use_breakable_cudagraph":true,"prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128,192,256,384,512,768,1024]}'
vllm-rlt serve "$INKLING" --served-model-name inkling --language-model-only \
  --async-scheduling --generation-config vllm --enable-prefix-caching \
  --max-num-batched-tokens 1024 --max-num-seqs 64 --gpu-memory-utilization 0.85 \
  -cc "$INKLING_CC" --rlt-async-prefill-lookahead --rlt-packed-prefill \
  --rlt-merge-decode-core --rlt-merge-prefill-core --rlt-boundary-policy lockstep
```

Set `INKLING` to the checkpoint path. **C1** sends `{"rlt_target_loops":3}`
in `vllm_xargs`. **C2** uses the same server and sets the target to 1, 2 or 3
per request. Both run the prompt at checkpoint depth. Enable prefix caching for
shared system prompts or multi-turn conversations. A later turn can reuse a
completed prompt block. A generated block becomes reusable only after a
checkpoint-depth request completes the block. Use `--no-enable-prefix-caching`
to reproduce the cache-off W1–W7 measurements.
Multi-pass Inkling with `loop_share_cache=true` runs without prefix reuse
because each pass overwrites the previous pass's attention KV.

For shallow-heavy queues where one-loop latency matters most, **C_mixed** replaces the last
policy argument with `--rlt-boundary-policy coalesced --rlt-mixed-core
--rlt-compact-mixed-core`. Coalescing can improve one-loop latency while
lengthening the three-loop tail. Both mixed CORE flags are required to share
projections and MoE across depths on a connector-free worker. Eligible decode
uses compact FULL with validated KV views. A supported PIECEWISE bucket uses
live per-depth attention. Other compact shapes use ragged eager execution.
Unavailable compact kernels select ordinary depth groups.

`--rlt-boundary-policy` accepts `auto`, `lockstep`, `coalesced` and `free`.
`free` schedules ready stages without a token-boundary preference.
`auto` honors the legacy finish/coalesce flags and defaults to `free`.
Without an explicit graph mode the CLI defaults to eager execution.
`--rlt-wavefront-prefill --rlt-prefill-chunk-size 16` enables prompt wavefronts.
`--rlt-self-speculation --rlt-decode-pipeline` enables tentative-token verification.

### Ouro-1.4B

Use the BF16 checkpoint at revision `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`,
synchronous scheduling, Triton attention and one GPU. This example captures
all 32 decode widths and the eight prompt buckets used at the 1,024-token
budget. Set `OURO` to the checkpoint path.

```bash
export VLLM_PLUGINS=rlt VLLM_USE_BREAKABLE_CUDAGRAPH=1
OURO_CC='{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE","use_breakable_cudagraph":true,"decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32],"prefill_cudagraph_capture_token_sizes":[128,256,384,512,640,768,896,1024]}'
vllm-rlt serve "$OURO" --served-model-name ouro --trust-remote-code \
  --dtype bfloat16 --attention-backend TRITON_ATTN --no-async-scheduling \
  --generation-config vllm --no-enable-prefix-caching --max-model-len 2048 \
  --max-num-seqs 32 --max-num-batched-tokens 1024 --gpu-memory-utilization 0.55 \
  -cc "$OURO_CC"
```

The **1,024 general preset** above bounds prompt work per batch. For bursts
of 32 concurrent 128-token prompts, use the **4,096 general preset**. Change
`--max-num-batched-tokens` to `4096` and the prefill grid to
`[128,256,512,1024,2048,3072,3968,4096]`. All 32 prompts fit in one batch.
Allow about **4.3 GiB for CUDA graph capture** at 4,096 on this H20-3e
configuration, including the conditional decode graphs. Fixed-four
requests set `{"rlt_target_loops":4}`. For learned per-token exits set
`{"rlt_exit_threshold":0.35,"rlt_min_loops":1,"rlt_max_loops":4}` in
`vllm_xargs`. Batched recurrent attention requires one rank, BF16 model and KV,
SM90 and loaded Triton attention implementations at every depth. Other
configurations use singleton execution and native KV backfill.
If conditional graph capture fails, Ouro serves with its ordinary per-pass
graphs.
Ouro with LoRA uses eager passes. Each prompt gets a separate physical
prefill batch with its own adapter mapping.

Both general presets infer their ordinary prefill layouts. For a workload with
known ragged prompt splits, opt in with `ouro_prefill_graph_layouts` in
`--additional-config`. The option requires batched PIECEWISE prefill.
Each list gives the exact per-request token counts in a batch. Include its
total in the prefill capture grid. For example,
`--additional-config '{"ouro_prefill_graph_layouts":[[2,124]]}'` uses a
126-token bucket for the two-request split. Leave the option unset for general
serving. To reuse completed prompt blocks across turns, replace
`--no-enable-prefix-caching` with `--enable-prefix-caching`. Fixed-four can
also publish completed generated blocks. Adaptive requests with an early-exit
policy publish only their full-depth prompt prefix.

## Documentation

- [Development log and functional validation](docs/plugin-development.md)
- [Ouro early-exit and GSM8K-87 evaluation](docs/accuracy.md)
- [RLT SiLU-and-Mul build and selection](docs/kernels.md)
- [Contributing](CONTRIBUTING.md)
- [Release history](CHANGELOG.md)

The project WeChat group is listed in the [community QR code](docs/assets/wechat-group-qrcode.jpg).
