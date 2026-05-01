import importlib.metadata

try:
    __version__ = importlib.metadata.version("folk-mem-zero")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.1.0"

try:
    from mem0.client.main import AsyncMemoryClient, MemoryClient  # noqa
    from mem0.memory.main import AsyncMemory  # noqa
except (ImportError, ModuleNotFoundError):
    pass
