"""
check_setup.py — sanity check of the environment, dataset and model weights.

Run from the project root:
    python src/check_setup.py

It prints one line per check ([OK] / [MISSING] / [FAIL]) and exits with code 1 if
anything required for Phase 1 is not in place. Nothing here is part of the method
comparison itself; it only exists so that a fresh clone can be verified quickly.
"""

import importlib
import os
import sys
from pathlib import Path

# Project root = the folder that contains src/. Using __file__ makes the script work
# no matter which directory it is started from.
ROOT = Path(__file__).resolve().parents[1]

SOTS_DIR = ROOT / "data" / "RESIDE-IN" / "test"
DF_DIR = ROOT / "third_party" / "DehazeFormer"
DF_WEIGHTS = DF_DIR / "saved_models" / "indoor"

# Collected problems; a non-empty list makes the script exit with an error code.
problems: list[str] = []


def report(ok: bool, label: str, detail: str = "", required: bool = True) -> None:
    """Print one check result and remember it if it is a required failure.

    ok:       did the check pass?
    label:    short name of what was checked
    detail:   extra information (versions, counts, hints)
    required: optional items (e.g. extra DehazeFormer variants) are reported but do
              not cause a failure exit code.
    """
    tag = "[OK]     " if ok else ("[MISSING]" if required else "[optional]")
    print(f"{tag} {label}" + (f" - {detail}" if detail else ""))
    if not ok and required:
        problems.append(label)


def check_python() -> None:
    """Accept Python 3.10–3.13 (the pinned packages have wheels for these); 3.11 is what was tested."""
    v = sys.version_info
    report((3, 10) <= (v.major, v.minor) <= (3, 13), "Python version",
           f"{v.major}.{v.minor}.{v.micro} ({sys.executable})")


def check_packages() -> None:
    """Import every package from requirements.txt and print its version.

    The import names differ from the pip names for some packages
    (opencv-python -> cv2, scikit-image -> skimage, pytorch-msssim -> pytorch_msssim).
    """
    modules = ["numpy", "cv2", "skimage", "scipy", "pandas", "matplotlib",
               "tqdm", "gradio", "torch", "torchvision", "timm", "pytorch_msssim"]
    for name in modules:
        try:
            mod = importlib.import_module(name)
            report(True, f"import {name}", getattr(mod, "__version__", "?"))
        except Exception as exc:  # noqa: BLE001 — we want to report any import problem
            report(False, f"import {name}", f"{type(exc).__name__}: {exc}")


def check_torch_cuda() -> None:
    """DehazeFormer's test.py calls .cuda() unconditionally, so a working CUDA GPU is required.

    We also run one small matrix multiplication on the GPU: `is_available()` can be True while
    kernels still fail (e.g. a wheel built without support for this GPU architecture).
    """
    try:
        import torch
    except ImportError:
        return  # already reported by check_packages
    if not torch.cuda.is_available():
        report(False, "CUDA available in PyTorch",
               f"torch {torch.__version__} (CPU-only build?) — reinstall from the cu126 index")
        return
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    try:
        a = torch.randn(256, 256, device="cuda")
        (a @ a).sum().item()  # .item() forces the kernel to actually run
        report(True, "CUDA available in PyTorch",
               f"{name}, compute capability {cap[0]}.{cap[1]}, CUDA {torch.version.cuda}")
    except Exception as exc:  # noqa: BLE001
        report(False, "CUDA kernel test", f"{type(exc).__name__}: {exc}")


def check_dehazeformer_imports() -> None:
    """DehazeFormer's model file does `from timm.models.layers import to_2tuple, trunc_normal_`.

    Newer timm versions moved these to `timm.layers` but keep the old path as a deprecated
    alias. If this import breaks, the official code cannot run unmodified.
    """
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the deprecation warning is expected and harmless
            from timm.models.layers import to_2tuple, trunc_normal_  # noqa: F401
        report(True, "timm.models.layers (needed by DehazeFormer)")
    except Exception as exc:  # noqa: BLE001
        report(False, "timm.models.layers (needed by DehazeFormer)", str(exc))


def check_sots() -> None:
    """SOTS-indoor test set: 500 hazy images, each with a same-named ground-truth image."""
    gt_dir, hazy_dir = SOTS_DIR / "GT", SOTS_DIR / "hazy"
    if not (gt_dir.is_dir() and hazy_dir.is_dir()):
        nested = SOTS_DIR / "test"
        hint = (" (found an extra 'test/test' level: move GT/ and hazy/ up one folder)"
                if nested.is_dir() else " (see README section 2)")
        report(False, "SOTS-indoor folders", f"expected {gt_dir} and {hazy_dir}{hint}")
        return
    gt = {f for f in os.listdir(gt_dir) if f.lower().endswith(".png")}
    hazy = {f for f in os.listdir(hazy_dir) if f.lower().endswith(".png")}
    unmatched = gt ^ hazy  # symmetric difference = files present in only one folder
    report(len(gt) == 500 and len(hazy) == 500 and not unmatched, "SOTS-indoor test set",
           f"{len(hazy)} hazy / {len(gt)} GT, {len(unmatched)} unmatched names")


def check_dehazeformer_files() -> None:
    """Official repo cloned into third_party/ and indoor weights in saved_models/indoor/."""
    report((DF_DIR / "test.py").is_file(), "DehazeFormer code in third_party/DehazeFormer",
           "" if (DF_DIR / "test.py").is_file() else "not cloned yet (Phase 1, step 4)")
    for variant, required in [("b", True), ("s", False), ("t", False)]:
        path = DF_WEIGHTS / f"dehazeformer-{variant}.pth"
        size = f"{path.stat().st_size / 1e6:.1f} MB" if path.is_file() else f"expected at {path}"
        report(path.is_file(), f"weights dehazeformer-{variant}.pth", size, required=required)


if __name__ == "__main__":
    print(f"Project root: {ROOT}\n")
    check_python()
    check_packages()
    check_torch_cuda()
    check_dehazeformer_imports()
    check_sots()
    check_dehazeformer_files()
    print()
    if problems:
        print(f"{len(problems)} required item(s) missing or failing: {', '.join(problems)}")
        sys.exit(1)
    print("All required checks passed.")
