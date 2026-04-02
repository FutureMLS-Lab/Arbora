"""Check all SpecForge dependencies are installed correctly."""

import importlib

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
    "yunchang": None,
    "setuptools": None,
    "torch": None,
    "torchvision": None,
    "torchaudio": None,
}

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

# openai-harmony has unusual import name
try:
    import openai_harmony  # noqa: F401

    print(f"  {'openai-harmony':20s} {'installed':20s} OK")
except ImportError:
    print(f"  {'openai-harmony':20s} {'MISSING':20s} FAIL")
    fail += 1

# specforge itself
try:
    import specforge  # noqa: F401

    ver = getattr(specforge, "__version__", "?")
    print(f"  {'specforge':20s} {ver:20s} OK")
except ImportError:
    print(f"  {'specforge':20s} {'MISSING':20s} FAIL")
    fail += 1

print()
if fail == 0:
    print("All dependencies OK!")
else:
    print(f"{fail} package(s) need attention.")
