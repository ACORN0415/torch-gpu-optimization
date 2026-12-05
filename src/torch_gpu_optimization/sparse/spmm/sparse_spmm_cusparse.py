"""Use the cuSPARSE CSR SpMM API as a fixed-buffer benchmark control."""

from contextlib import ExitStack, contextmanager
import ctypes as C
from functools import lru_cache
from pathlib import Path

import torch


# CUDA library_types.h and cusparse.h ABI constants.
_FLOAT32 = 0
_INPUT_TYPES = {torch.float16: 2, torch.bfloat16: 14}
_INDEX32 = 2
_ZERO_BASE = 0
_ROW_MAJOR = 2
_NON_TRANSPOSE = 0
CUSPARSE_METHODS = {
    "cusparse-alg2": (6, False),
    "cusparse-alg3": (12, False),
    "cusparse-alg3-prepared": (12, True),
}


@lru_cache(maxsize=1)
def _library():
    wheel_path = Path(torch.__file__).resolve().parent.parent / "nvidia/cusparse/lib/libcusparse.so.12"
    library = C.CDLL(str(wheel_path) if wheel_path.is_file() else "libcusparse.so.12")
    pointer, integer, size = C.c_void_p, C.c_int, C.c_int64
    multiply = [pointer, integer, integer, pointer, pointer, pointer, pointer, pointer, integer, integer]
    signatures = {
        "Create": [pointer],
        "Destroy": [pointer],
        "GetVersion": [pointer, pointer],
        "SetStream": [pointer, pointer],
        "CreateCsr": [pointer, size, size, size, pointer, pointer, pointer, integer, integer, integer, integer],
        "DestroySpMat": [pointer],
        "CreateDnMat": [pointer, size, size, size, pointer, integer, integer],
        "DestroyDnMat": [pointer],
        "SpMM_bufferSize": [*multiply, pointer],
        "SpMM_preprocess": [*multiply, pointer],
        "SpMM": [*multiply, pointer],
        "GetErrorString": [integer],
    }
    for name, types in signatures.items():
        function = getattr(library, "cusparse" + name)
        function.argtypes = types
        function.restype = C.c_char_p if name == "GetErrorString" else integer
    return library


def _call(name, *args):
    library = _library()
    status = getattr(library, "cusparse" + name)(*args)
    if status:
        detail = library.cusparseGetErrorString(status).decode()
        raise RuntimeError(f"cusparse{name}: {detail} ({status})")


def _descriptor(resources, name, destroy, *args):
    descriptor = C.c_void_p()
    _call(name, C.byref(descriptor), *args)
    resources.callback(_call, destroy, descriptor)
    return descriptor


def cusparse_version():
    with ExitStack() as resources:
        handle = _descriptor(resources, "Create", "Destroy")
        version = C.c_int()
        _call("GetVersion", handle, C.byref(version))
    return version.value


@contextmanager
def cusparse_spmm(method, offsets, columns, values, dense, output):
    """Yield a fixed-address launch and the external workspace size.

    Finish launches and graph replays inside this context. Order writes on
    other streams before launch, including any preprocessing work.
    """
    inputs = offsets, columns, values, dense, output
    if (not dense.is_cuda or any(t.device != dense.device or not t.is_contiguous() for t in inputs)
            or offsets.dtype != torch.int32 or columns.dtype != torch.int32
            or values.dtype != dense.dtype or dense.dtype not in _INPUT_TYPES
            or output.dtype != torch.float32 or offsets.ndim != 1 or columns.ndim != 1
            or values.shape != columns.shape or dense.ndim != 2
            or output.shape != (offsets.numel() - 1, dense.shape[1])):
        raise ValueError("expected CUDA int32 CSR, contiguous FP16/BF16 inputs and a contiguous FP32 output")

    algorithm, preprocess = CUSPARSE_METHODS[method]
    dtype = _INPUT_TYPES[dense.dtype]
    with torch.cuda.device(dense.device), ExitStack() as resources:
        handle = _descriptor(resources, "Create", "Destroy")
        sparse = _descriptor(resources, "CreateCsr", "DestroySpMat", output.shape[0], dense.shape[0],
                             columns.numel(), offsets.data_ptr(), columns.data_ptr(), values.data_ptr(),
                             _INDEX32, _INDEX32, _ZERO_BASE, dtype)
        right = _descriptor(resources, "CreateDnMat", "DestroyDnMat", *dense.shape, dense.stride(0),
                            dense.data_ptr(), dtype, _ROW_MAJOR)
        result = _descriptor(resources, "CreateDnMat", "DestroyDnMat", *output.shape, output.stride(0),
                             output.data_ptr(), _FLOAT32, _ROW_MAJOR)
        alpha, beta = C.c_float(1), C.c_float(0)
        args = (handle, _NON_TRANSPOSE, _NON_TRANSPOSE, C.byref(alpha), sparse, right, C.byref(beta),
                result, _FLOAT32, algorithm)
        _call("SetStream", handle, torch.cuda.current_stream(dense.device).cuda_stream)
        size = C.c_size_t()
        _call("SpMM_bufferSize", *args, C.byref(size))
        workspace = torch.empty(size.value, device=dense.device, dtype=torch.uint8)
        if preprocess:
            _call("SpMM_preprocess", *args, workspace.data_ptr())

        def launch():
            _call("SetStream", handle, torch.cuda.current_stream(dense.device).cuda_stream)
            _call("SpMM", *args, workspace.data_ptr())
            return output

        try:
            yield launch, size.value
        finally:
            torch.cuda.synchronize(dense.device)
