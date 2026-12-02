"""InsightFace wrapper: SCRFD detection + ArcFace R100 embeddings."""
from __future__ import annotations

import glob
import os
import site
import sys
from functools import lru_cache

# Handles returned by os.add_dll_directory must stay alive, else the directory
# is dropped from the DLL search path again.
_DLL_HANDLES: list = []


def _register_nvidia_dlls() -> None:
    """Expose pip-installed CUDA/cuDNN DLLs on Windows (no system CUDA needed)."""
    if not sys.platform.startswith("win"):
        return
    roots = {os.path.join(sys.prefix, "Lib", "site-packages")}
    try:
        roots.update(site.getsitepackages())
    except Exception:
        pass
    try:
        roots.add(site.getusersitepackages())
    except Exception:
        pass
    for root in roots:
        for bin_dir in glob.glob(os.path.join(root, "nvidia", "*", "bin")):
            try:
                _DLL_HANDLES.append(os.add_dll_directory(bin_dir))
            except OSError:
                pass
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


_register_nvidia_dlls()

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from insightface.app import FaceAnalysis  # noqa: E402


@lru_cache(maxsize=1)
def _cuda_usable() -> bool:
    """Actually load the CUDA EP on a trivial graph; True only if it survives."""
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return False
    try:
        import onnx
        from onnx import TensorProto, helper

        node = helper.make_node("Relu", ["x"], ["y"])
        graph = helper.make_graph(
            [node],
            "probe",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        # ORT 1.22 supports IR <= 10; the onnx package defaults to a newer IR,
        # which would make this probe fail and wrongly report "CPU only".
        model.ir_version = 10
        opts = ort.SessionOptions()
        opts.log_severity_level = 4
        ort.set_default_logger_severity(4)
        sess = ort.InferenceSession(
            model.SerializeToString(),
            opts,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        return "CUDAExecutionProvider" in sess.get_providers()
    except Exception:
        return False
    finally:
        try:
            ort.set_default_logger_severity(3)
        except Exception:
            pass


def pick_ctx_id() -> int:
    """0 = GPU (only when CUDA really loads), -1 = CPU."""
    return 0 if _cuda_usable() else -1


class Recognizer:
    def __init__(self, model: str = "buffalo_l", det_size=(640, 640), ctx_id: int | None = None):
        ctx = pick_ctx_id() if ctx_id is None else ctx_id
        self.app = FaceAnalysis(
            name=model,
            allowed_modules=["detection", "recognition"],  # skip landmarks/genderage -> faster
        )
        try:
            self.app.prepare(ctx_id=ctx, det_size=tuple(det_size))
        except Exception as exc:  # e.g. CUDA present but unusable at session time
            if ctx < 0:
                raise
            print(f"[warn] GPU init failed ({exc}); falling back to CPU")
            self.app = FaceAnalysis(name=model, allowed_modules=["detection", "recognition"])
            self.app.prepare(ctx_id=-1, det_size=tuple(det_size))
            ctx = -1
        self.ctx_id = ctx

    @property
    def device(self) -> str:
        return "GPU (CUDA)" if self.ctx_id >= 0 else "CPU"

    def detect(self, frame: np.ndarray):
        return self.app.get(frame)

    @staticmethod
    def embed(face) -> np.ndarray:
        return np.asarray(face.normed_embedding, dtype=np.float32)
