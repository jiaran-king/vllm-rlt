from importlib.util import find_spec
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="session", autouse=True)
def inkling_cpu_imports():
    with pytest.MonkeyPatch.context() as patch:
        if find_spec("vllm") is not None:
            from vllm.triton_utils import HAS_TRITON, gl, gluon, triton

            if not HAS_TRITON and not hasattr(gl, "nvidia"):
                # Pinned Inkling resolves these symbols at import in CPU graph tests.
                patch.setattr(gl, "nvidia", SimpleNamespace(blackwell=object()), raising=False)
                patch.setattr(gluon, "jit", triton.jit, raising=False)
        yield
