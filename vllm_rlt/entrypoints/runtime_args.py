"""Map explicit RLT launch flags to the vLLM engine configuration."""

from argparse import Action, ArgumentError, ArgumentParser, BooleanOptionalAction, Namespace

from vllm_rlt.config import BOUNDARY_POLICIES, LoopRuntimeConfig

_BOOL_OPTIONS = {
    "trace-steps": "Log loop steps and Ouro's committed depths.",
    "wavefront-prefill": "Schedule Inkling prompt chunks at different CORE depths.",
    "packed-prefill": "Pack mixed Inkling prefill CORE rows into one ragged batch.",
    "decode-pipeline": "Start the next Inkling token before draft validation.",
    "mixed-core": "Enable mixed-depth Inkling CORE. Connector-free serving also requires "
    "--rlt-compact-mixed-core to share projections across depths.",
    "compact-mixed-core": "With --rlt-mixed-core, use eligible compact FULL decode or "
    "PIECEWISE/ragged eager CORE. Pair with coalesced for shallow-heavy Inkling traffic.",
    "self-speculation": "Enable Inkling's single-candidate greedy draft.",
    "merge-decode-core": "Run terminal and continuing Inkling decode rows together at each depth.",
    "merge-prefill-core": "Share each CORE with terminal rows and rows that continue past it.",
    "decode-state-slots": "Keep Inkling decode state in GPU buffers indexed by MRv2 request slot.",
    "batch-decode-coda": "Allow one ready terminal CORE before sampling a decode batch.",
    "finish-decode-token": "Finish ready CORE work before starting the next decode token.",
    "coalesce-boundaries": "Coalesce partial decode boundaries and prioritize prompt admission.",
    "silu-and-mul": "Use the compiled RLT SiLU-and-Mul kernel in Ouro.",
}


class _BoundaryPolicyAction(Action):
    def __call__(self, parser, namespace, values, option_string=None):
        previous = getattr(namespace, self.dest, None)
        if previous is not None and previous != values:
            raise ArgumentError(self, f"{previous!r} conflicts with {values!r}")
        setattr(namespace, self.dest, values)


def add_runtime_args(parser: ArgumentParser) -> None:
    group = parser.add_argument_group("RLT")
    for option, help_text in _BOOL_OPTIONS.items():
        if option in ("finish-decode-token", "coalesce-boundaries"):
            flags = group.add_mutually_exclusive_group()
            flags.add_argument(f"--rlt-{option}", action="store_true", default=None, help=help_text)
            flags.add_argument(
                f"--no-rlt-{option}",
                dest="rlt_" + option.replace("-", "_"),
                action="store_false",
                default=None,
            )
        else:
            group.add_argument(f"--rlt-{option}", action=BooleanOptionalAction, help=help_text)
    group.add_argument(
        "--rlt-boundary-policy",
        action=_BoundaryPolicyAction,
        choices=BOUNDARY_POLICIES,
        help="Inkling decode boundaries. Lockstep finishes the current token, coalesced groups "
        "partial boundaries, and free schedules ready work. Auto follows legacy flags or "
        "defaults to free.",
    )
    group.add_argument(
        "--rlt-prefill-chunk-size", type=int, help="Maximum prompt tokens in a wavefront chunk."
    )


def apply_runtime_args(args: Namespace) -> None:
    options = dict(args.additional_config or {})
    for flag in (*_BOOL_OPTIONS, "prefill-chunk-size", "boundary-policy"):
        key = "rlt_" + flag.replace("-", "_")
        value = getattr(args, key)
        if value is not None:
            options[key] = value
    LoopRuntimeConfig.from_additional_config(options)
    args.additional_config = options
    if args.scheduler_cls is None:
        args.scheduler_cls = (
            "vllm_rlt.core.async_scheduler.LoopAsyncScheduler"
            if args.async_scheduling
            else "vllm_rlt.core.loop_scheduler.LoopScheduler"
        )
    if args.worker_cls == "auto":
        args.worker_cls = "vllm_rlt.worker.loop_worker.LoopWorker"
