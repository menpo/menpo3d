"""A scene is plain NumPy data: a list of items (meshes, line sets, markers, vectors, labels) and a camera.

Nothing here touches OpenGL, so a scene can be built anywhere (a notebook kernel, a script) and drawn by whichever
renderer is attached. Items are immutable once added and the list is replaced, never edited, so the render thread can
read a scene while another thread changes it without a lock.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias

import itertools
import threading

import numpy as np
from matplotlib.colors import Colormap
from numpy.typing import ArrayLike, NDArray

from .camera import OrbitCamera

if TYPE_CHECKING:
    from menpo.visualize.types import Colour

#: a scene item: its ``kind`` (mesh, lines, markers, vectors, labels, colorbar, text) and the arrays that go with it
Item: TypeAlias = dict[str, Any]
#: RGB in 0..1
RGB: TypeAlias = tuple[float, ...]
#: where screen text goes: a corner name or (x, y) as image fractions
TextPosition: TypeAlias = str | tuple[float, float]

_ids = itertools.count(1)

DEFAULT_COLOUR = (0.85, 0.75, 0.65)


def _f4(a: ArrayLike, shape_tail: int) -> NDArray[np.float32]:
    a = np.ascontiguousarray(a, dtype="f4")
    if a.ndim != 2 or a.shape[1] != shape_tail:
        raise ValueError(f"expected an (n, {shape_tail}) array, got {a.shape}")
    return a


def _rgb(colour: Colour) -> RGB:
    if isinstance(colour, str):
        from matplotlib.colors import to_rgb

        colour = to_rgb(colour)
    return tuple(float(c) for c in colour)


class Scene:
    def __init__(
        self, name: str | int | None = None, background: Colour = (1.0, 1.0, 1.0)
    ) -> None:
        self.id = f"scene{next(_ids)}"
        self.name = name or self.id
        self.background = _rgb(background)
        self.items: tuple[Item, ...] = ()  # replaced, never mutated
        self.version = 0
        self.camera = OrbitCamera()
        self.camera_fitted = False
        self.needs_fit = True  # new content after a clear re-frames the camera only if it is somewhere else or another size
        self.listeners: list[
            Callable[[Scene], None]
        ] = []  # called with the scene after every change (the hub wakes its viewers)
        self._lock = threading.Lock()

    # ---- editing
    def _changed(self) -> None:
        self.version += 1
        for listener in list(self.listeners):
            listener(self)

    def _add(self, item: Item) -> Item:
        with self._lock:
            self.items = self.items + (item,)
        self._changed()
        return item

    def clear(self) -> None:
        with self._lock:
            self.items = ()
        self.needs_fit = True
        self._changed()

    def add_mesh(
        self,
        points: ArrayLike,
        trilist: ArrayLike,
        colour: Colour = DEFAULT_COLOUR,
        mode: str = "surface",
        alpha: float = 1.0,
        line_width: float = 1.0,
        colours: ArrayLike | None = None,
        tcoords: ArrayLike | None = None,
        texture: ArrayLike | None = None,
        ambient: float = 0.0,
        specular: float = 0.0,
        marker_size: float | None = None,
    ) -> Item:
        """mode: 'surface' | 'wireframe' | 'points' | 'fancymesh'. colours: per-vertex RGB in 0..1. texture: (h, w, 3) uint8."""
        points = _f4(points, 3)
        item = dict(
            kind="mesh",
            points=points,
            trilist=np.ascontiguousarray(trilist, dtype="i4"),
            colour=_rgb(colour),
            mode=mode,
            alpha=float(alpha),
            line_width=float(line_width),
            colours=None if colours is None else _f4(colours, 3),
            tcoords=None if tcoords is None else _f4(tcoords, 2),
            texture=None
            if texture is None
            else np.ascontiguousarray(texture, np.uint8),
            ambient=float(ambient),
            specular=float(specular),
            marker_size=marker_size,
        )
        return self._add(item)

    def add_lines(
        self,
        points: ArrayLike,
        edges: ArrayLike,
        colour: Colour = (1, 0, 0),
        width: float = 2.0,
        alpha: float = 1.0,
    ) -> Item:
        return self._add(
            dict(
                kind="lines",
                points=_f4(points, 3),
                edges=np.ascontiguousarray(edges, dtype="i4").reshape(-1, 2),
                colour=_rgb(colour),
                width=float(width),
                alpha=float(alpha),
            )
        )

    def add_markers(
        self,
        points: ArrayLike,
        size: float,
        colour: Colour = (1, 0, 0),
        style: str = "sphere",
        alpha: float = 1.0,
        step: int | None = None,
    ) -> Item:
        """size is the sphere's diameter in scene units (Mayavi's scale_factor); style 'point' draws square pixels."""
        points = _f4(points, 3)
        if step:
            points = points[:: int(step)]
        return self._add(
            dict(
                kind="markers",
                points=points,
                size=float(size),
                colour=_rgb(colour),
                style=style,
                alpha=float(alpha),
            )
        )

    def add_vectors(
        self,
        points: ArrayLike,
        vectors: ArrayLike,
        colour: Colour = (1, 0, 0),
        scale: float = 1.0,
        width: float = 2.0,
        alpha: float = 1.0,
        step: int | None = None,
    ) -> Item:
        """Arrows from points along vectors; the arrow's length is |vector| * scale (Mayavi's quiver3d)."""
        points, vectors = _f4(points, 3), _f4(vectors, 3)
        if step:
            points, vectors = points[:: int(step)], vectors[:: int(step)]
        return self._add(
            dict(
                kind="vectors",
                points=points,
                vectors=vectors,
                colour=_rgb(colour),
                scale=float(scale),
                width=float(width),
                alpha=float(alpha),
            )
        )

    def add_labels(
        self,
        points: ArrayLike,
        texts: Sequence[object],
        colour: Colour = (0, 0, 0),
        size: float | None = None,
    ) -> Item:
        """Text anchored at 3D points, drawn by the client (size is the text height in scene units)."""
        return self._add(
            dict(
                kind="labels",
                points=_f4(points, 3),
                texts=[str(t) for t in texts],
                colour=_rgb(colour),
                size=size,
            )
        )

    def add_colorbar(
        self,
        cmap: str | Colormap = "jet",
        vmin: float = 0.0,
        vmax: float = 1.0,
        title: str | None = None,
        position: str = "right",
        colour: Colour = (0, 0, 0),
        n_ticks: int = 5,
        length: float = 0.5,
        thickness: float = 0.035,
        label_size: float = 0.032,
    ) -> Item:
        """A colour bar in screen space (``position``: right, left, top or bottom). Sizes are fractions of the image height."""
        from .colormap import get_cmap

        if position not in ("right", "left", "top", "bottom"):
            raise ValueError("position must be right, left, top or bottom")
        lut = (get_cmap(cmap)(np.linspace(0, 1, 256))[:, :3] * 255).astype("u1")
        return self._add(
            dict(
                kind="colorbar",
                lut=lut,
                vmin=float(vmin),
                vmax=float(vmax),
                title=title,
                position=position,
                colour=_rgb(colour),
                n_ticks=max(2, int(n_ticks)),
                length=float(length),
                thickness=float(thickness),
                label_size=float(label_size),
            )
        )

    def add_text(
        self,
        text: object,
        position: TextPosition = "top-left",
        colour: Colour = (0, 0, 0),
        size: float = 0.04,
        background: Colour | None = None,
    ) -> Item:
        """Text in screen space, e.g. statistics. ``position``: a corner ('top-left', 'bottom-right', ...) or (x, y) as image fractions;
        ``size`` is the line height as a fraction of the image height. Several lines are one string with newlines."""
        if not isinstance(position, str):
            position = (float(position[0]), float(position[1]))
        return self._add(
            dict(
                kind="text",
                text=str(text),
                position=position,
                colour=_rgb(colour),
                size=float(size),
                background=None if background is None else _rgb(background),
            )
        )

    # ---- queries
    def bounds(self) -> tuple[NDArray[Any], NDArray[Any]] | None:
        boxes = [
            (i["points"].min(0), i["points"].max(0))
            for i in self.items
            if len(i.get("points", ()))
        ]
        if not boxes:
            return None
        return np.min([b[0] for b in boxes], 0), np.max([b[1] for b in boxes], 0)

    def ensure_camera(self) -> None:
        """Frame new content. The first content is always framed. After a clear, a mesh of the same size in about the same
        place keeps the user's view (browsing through similar shapes), anything else is re-framed (like Mayavi's reset)."""
        if not self.needs_fit:
            return
        box = self.bounds()
        if box is None:
            return
        lo, hi = box
        centre, radius = (lo + hi) / 2, max(float(np.linalg.norm(hi - lo)) / 2, 1e-9)
        cam = self.camera
        if (
            not self.camera_fitted
            or not (0.33 <= radius / cam.radius <= 3)
            or np.linalg.norm(centre - cam.target) > 2 * cam.radius
        ):
            cam.fit(lo, hi)
        self.camera_fitted = True
        self.needs_fit = False

    def fit_camera(self) -> None:
        box = self.bounds()
        if box is not None:
            self.camera.fit(*box)
            self.camera_fitted = True
            self.needs_fit = False

    def labels(self) -> list[dict[str, Any]]:
        """What the browser draws on top of the frame: [{text, x, y, z, colour, size}] in scene units."""
        out = []
        for item in self.items:
            if item["kind"] == "labels":
                size = item["size"] or float(self.camera.radius) * 0.03
                for text, (x, y, z) in zip(item["texts"], item["points"]):
                    out.append(
                        dict(
                            text=text,
                            p=[float(x), float(y), float(z)],
                            colour=item["colour"],
                            size=size,
                        )
                    )
        return out

    def n_triangles(self) -> int:
        return int(sum(len(i["trilist"]) for i in self.items if i["kind"] == "mesh"))
