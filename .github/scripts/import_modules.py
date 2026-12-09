"""Import every module of the installed package on a machine without a GPU.

A module passes when it imports. A module is skipped when its import stops on
one of the optional third-party packages below, which CI does not install, or
when it is listed in NEEDS_CUDA because it touches the CUDA runtime at import
time. Anything else is a failure.

    python .github/scripts/import_modules.py
"""

import importlib
import pkgutil
import sys

import torch_gpu_optimization

# Benchmark and model dependencies that CI leaves out.
OPTIONAL = {"transformers", "pyarrow", "vllm", "torchao", "safetensors", "huggingface_hub"}

# Modules that need a CUDA device while importing.
NEEDS_CUDA = set()


def main():
    names = ["torch_gpu_optimization"]
    names += sorted(module.name for module in pkgutil.walk_packages(
        torch_gpu_optimization.__path__, "torch_gpu_optimization.", onerror=lambda name: None))
    imported, skipped, failed = 0, [], []
    for name in names:
        if name in NEEDS_CUDA:
            skipped.append((name, "needs CUDA at import"))
            continue
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as error:
            if error.name and error.name.split(".")[0] in OPTIONAL:
                skipped.append((name, f"optional dependency {error.name}"))
            else:
                failed.append((name, repr(error)))
        except Exception as error:  # report every broken module, not only the first
            failed.append((name, repr(error)))
        else:
            imported += 1
    for name, reason in skipped:
        print("skip", name, "-", reason)
    for name, reason in failed:
        print("FAIL", name, "-", reason)
    print(f"{len(names)} modules: {imported} imported, {len(skipped)} skipped, {len(failed)} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
