"""One thread owns the OpenGL context (EGL contexts belong to the thread that made them). Offline renders, the
notebook widget and the standalone window all go through it."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .camera import OrbitCamera
    from .gl import GLRenderer
    from .scene import Scene

_worker: Worker | None = None
_lock = threading.Lock()


class Worker:
    def __init__(self, backend: str | None = None, samples: int = 4) -> None:
        self.renderer: GLRenderer | None = None
        self._error = ""
        self._backend, self._samples = backend, samples
        self.pool = ThreadPoolExecutor(
            1, thread_name_prefix="menpo3d-gl", initializer=self._init
        )
        self.pool.submit(
            lambda: None
        ).result()  # start the thread now; raises here if there is no GL
        if self.renderer is None:
            raise RuntimeError(self._error)

    def _init(self) -> None:
        from .gl import GLRenderer

        try:
            self.renderer = GLRenderer(self._backend, self._samples)
        except Exception as error:  # noqa: BLE001
            self._error = f"could not start the OpenGL renderer: {error}"

    @property
    def gl_info(self) -> str:
        assert self.renderer is not None  # set on the GL thread by the constructor
        return self.renderer.gl_info

    def call(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Run fn(renderer, *args) on the GL thread and wait for the result."""
        return self.pool.submit(fn, self.renderer, *args).result()

    def run(self, fn: Callable[..., Any], *args: Any) -> asyncio.Future[Any]:
        """Awaitable version for asyncio code."""
        return asyncio.get_running_loop().run_in_executor(
            self.pool, fn, self.renderer, *args
        )

    def render(
        self,
        scene: Scene,
        camera: OrbitCamera,
        width: int,
        height: int,
        style: dict[str, Any] | None = None,
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        return self.call(
            lambda r, *a: _copy(r.render(*a)), scene, camera, width, height, style
        )


def _copy(
    result: tuple[NDArray[Any], NDArray[Any]],
) -> tuple[NDArray[Any], NDArray[Any]]:
    rgb, mvp = result
    return rgb.copy(), mvp


def get_worker() -> Worker:
    global _worker
    with _lock:
        if _worker is None:
            _worker = Worker()
        return _worker
