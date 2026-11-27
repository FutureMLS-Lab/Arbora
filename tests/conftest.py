"""Import stub for the CPU-only unit tests of the Arbora parts."""

import sys

# mooncake needs libcuda at import time; without a GPU driver the CPU tests use a stand-in module.
try:
    import mooncake.store  # noqa: F401
except ImportError:
    import types
    from unittest import mock

    sys.modules["mooncake"] = types.ModuleType("mooncake")
    sys.modules["mooncake.store"] = mock.MagicMock()
