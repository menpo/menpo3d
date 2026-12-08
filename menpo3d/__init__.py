from . import correspond
from . import io
from . import mesh
from . import rasterize
from . import unwrap
from . import visualize


try:
    from ._version import __version__
except ImportError:  # not installed, e.g. a source checkout that was never built
    from importlib.metadata import PackageNotFoundError, version as _version

    try:
        __version__ = _version("menpo3d")
    except PackageNotFoundError:
        __version__ = "unknown"


def __getattr__(name: str) -> object:
    # menpo3d.barycentric used to be imported here (it added methods to menpo's meshes, which menpo has now): it
    # is still there for code that uses it without importing it, and warns that it is deprecated
    if name == "barycentric":
        import importlib

        return importlib.import_module("menpo3d.barycentric")
    raise AttributeError(f"module 'menpo3d' has no attribute {name!r}")
