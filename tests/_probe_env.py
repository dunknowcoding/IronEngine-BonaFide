"""Probe runtime for required + optional modules. CI / setup helper."""
import sys
import importlib.util
import importlib.metadata
import platform


CORE = ["torch", "numpy", "loguru", "rich", "imageio", "PIL", "pygltflib", "pytest"]
OPTIONAL = [
    "pytestqt",
    "wgpu",
    "cupy",
    "gsplat",
    "nvdiffrast",
    "warp",
    "tinycudann",
    "pyktx",
    "openvdb",
    "pxr",
    "PySide6",
    "ironengine_3d_creator",
    "ironengine_sim",
]


def main() -> int:
    print(f"python  {sys.version.split()[0]}  ({sys.executable})")
    print()
    print("Platform", platform.platform())
    for package in ("numpy", "torch", "pytest", "wgpu", "gsplat", "warp-lang"):
        try:
            print(package, importlib.metadata.version(package))
        except importlib.metadata.PackageNotFoundError:
            print(package, "not installed")
    runtime_failed = False
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            print("PyTorch CUDA build", torch.version.cuda)
            print("CUDA available", torch.cuda.is_available())
            for index in range(torch.cuda.device_count()):
                print("GPU", index, torch.cuda.get_device_name(index),
                      torch.cuda.get_device_capability(index))
        except (ImportError, OSError, RuntimeError, AssertionError) as exc:
            print("PyTorch runtime check failed", exc)
            runtime_failed = True
    print("CORE")
    missing_core = []
    for m in CORE:
        ok = importlib.util.find_spec(m) is not None
        print(f"  {m:<22} {'+' if ok else '-'}")
        if not ok:
            missing_core.append(m)
    print()
    print("OPTIONAL")
    for m in OPTIONAL:
        ok = importlib.util.find_spec(m) is not None
        print(f"  {m:<22} {'+' if ok else '-'}")
    print()
    if missing_core:
        print(f"MISSING CORE: {missing_core}")
        return 1
    return int(runtime_failed)


if __name__ == "__main__":
    sys.exit(main())
