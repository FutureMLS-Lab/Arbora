"""Check all SpecForge dependencies are installed correctly."""

import importlib
import subprocess
import sys

deps = {
    "sglang": "0.5.9",
    "transformers": "4.57.1",
    "datasets": None,
    "accelerate": None,
    "pydantic": None,
    "wandb": None,
    "tensorboard": None,
    "tqdm": None,
    "psutil": None,
    "numpy": None,
    "ninja": None,
    "packaging": None,
    "qwen_vl_utils": None,
    "setuptools": None,
    "torch": None,
    "torchvision": None,
    "torchaudio": None,
}

# These packages need GPU at import time, check via pip list instead
gpu_only_deps = {"yunchang": None}

fail = 0
for pkg, expect_ver in deps.items():
    try:
        mod = importlib.import_module(pkg)
        ver = getattr(mod, "__version__", "?")
        status = "OK"
        if expect_ver and ver != expect_ver:
            status = f"VERSION MISMATCH (want {expect_ver})"
            fail += 1
        print(f"  {pkg:20s} {ver:20s} {status}")
    except ImportError:
        print(f"  {pkg:20s} {'MISSING':20s} FAIL")
        fail += 1

# Check GPU-only packages via pip list (they crash on import without GPU)
pip_list = subprocess.run(
    [sys.executable, "-m", "pip", "list", "--format=freeze"],
    capture_output=True,
    text=True,
)
installed = {}
for line in pip_list.stdout.strip().split("\n"):
    if "==" in line:
        name, ver = line.split("==", 1)
        installed[name.lower()] = ver

for pkg, expect_ver in gpu_only_deps.items():
    pip_name = pkg.replace("_", "-").lower()
    if pip_name in installed:
        ver = installed[pip_name]
        status = "OK (GPU-only, checked via pip)"
        if expect_ver and ver != expect_ver:
            status = f"VERSION MISMATCH (want {expect_ver})"
            fail += 1
        print(f"  {pkg:20s} {ver:20s} {status}")
    else:
        print(f"  {pkg:20s} {'MISSING':20s} FAIL")
        fail += 1

# openai-harmony
oh_name = "openai-harmony"
if oh_name in installed:
    print(f"  {'openai-harmony':20s} {installed[oh_name]:20s} OK")
else:
    print(f"  {'openai-harmony':20s} {'MISSING':20s} FAIL")
    fail += 1

# specforge itself (imports yunchang which needs GPU, so check via pip)
if "specforge" in installed:
    print(f"  {'specforge':20s} {installed['specforge']:20s} OK")
else:
    print(f"  {'specforge':20s} {'MISSING':20s} FAIL")
    fail += 1

print()
if fail == 0:
    print("All dependencies OK!")
else:
    print(f"{fail} package(s) need attention.")
