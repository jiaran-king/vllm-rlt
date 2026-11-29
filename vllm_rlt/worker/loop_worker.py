"""Use the upstream worker lifecycle with the loop model runner."""

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu_worker import Worker

from vllm_rlt.config import loop_graph_mode


class LoopWorker(Worker):
    def extend_kv_cache(self, num_blocks):
        super().extend_kv_cache(num_blocks)
        notify = getattr(self.model_runner.model_state, "on_kv_committed", None)
        if notify is not None:
            notify(num_blocks)

    def _make_model_runner(self):
        from vllm_rlt.worker.loop_model_runner import LoopModelRunner

        parallel = self.vllm_config.parallel_config
        if parallel.data_parallel_size > 1 or parallel.pipeline_parallel_size > 1:
            raise ValueError("rlt loop execution currently requires DP=1 and PP=1")
        graph_config = self.vllm_config.compilation_config
        # UniProc constructs its scheduler later with this same compilation config.
        graph_mode = graph_config._rlt_op_graph_mode = loop_graph_mode(graph_config)
        # RLT forwards run a single op. The upstream whole-model graph cannot replay them.
        graph_config.cudagraph_mode = CUDAGraphMode.NONE
        return LoopModelRunner(self.vllm_config, self.device, graph_mode)
