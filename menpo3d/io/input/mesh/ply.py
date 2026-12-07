r"""A VTK-free PLY reader that reproduces what ``vtkPLYReader`` returned.

Like VTK, vertex positions and texture coordinates are read as float32, faces are kept
as polygons (and later split into triangles), and the colours are the vertex
``red/green/blue`` (or ``diffuse_*``) properties.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from collections.abc import Sequence
    from numpy.typing import NDArray
    from pathlib import Path

import math
import re

import numpy as np

_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}  # fmt: skip


class PlyData:
    def __init__(
        self,
        points: NDArray[Any],
        tcoords: NDArray[Any] | None,
        colours: NDArray[Any] | None,
        counts: NDArray[Any],
        connectivity: NDArray[Any],
    ) -> None:
        self.points = points  # (n, 3) float32
        self.tcoords = tcoords  # (n, 2) float32 or None
        self.colours = colours  # (n, 3 or 4) float64 in [0, 1] or None
        self.counts = counts
        self.connectivity = connectivity


# name, kind ("scalar" or "list"), numpy type of the values, numpy type of the count (lists)
_Prop = tuple[str, str, str, str | None]
# (name, numpy type, shape) of the columns of a structured dtype
_Field = tuple[str, str, tuple[int, ...] | None]
# name -> the array of a scalar property, or (counts, values) of a list property
_ElementValues = dict[str, Any]


class _Element(TypedDict):
    name: str
    count: int
    props: list[_Prop]


_END_HEADER = re.compile(rb"^end_header[ \t]*\r?$", re.MULTILINE)


def _parse_header(raw: bytes) -> tuple[str, list[_Element], int]:
    # a line of its own: "end_header" inside a comment (or in the binary body) is not the end
    found = _END_HEADER.search(raw) if raw.startswith(b"ply") else None
    if found is None:
        raise ValueError("Not a PLY file")
    end = found.start()
    newline = raw.find(b"\n", end)
    if newline < 0:  # nothing after end_header: an empty body
        newline = len(raw) - 1
    body_start = newline + 1
    fmt: str | None = None
    elements: list[_Element] = []
    for line in raw[:end].decode("ascii", "replace").splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "format":
            fmt = fields[1]
        elif fields[0] == "element":
            elements.append({"name": fields[1], "count": int(fields[2]), "props": []})
        elif fields[0] == "property":
            if not elements:
                raise ValueError("A PLY property is declared before any element")
            kinds = fields[2:4] if fields[1] == "list" else fields[1:2]
            unknown = [k for k in kinds if k not in _TYPES]
            if unknown:
                raise ValueError(
                    "Unsupported PLY property type {!r}".format(unknown[0])
                )
            prop: _Prop
            if fields[1] == "list":
                prop = (
                    fields[4],
                    "list",
                    _TYPES[fields[3]],
                    _TYPES[fields[2]],
                )  # name, item, count
            else:
                prop = (fields[2], "scalar", _TYPES[fields[1]], None)
            elements[-1]["props"].append(prop)
    if fmt is None or fmt not in (
        "ascii",
        "binary_little_endian",
        "binary_big_endian",
    ):
        raise ValueError("Unsupported PLY format {}".format(fmt))
    if b"\r\n" == raw[newline - 1 : newline + 1]:
        pass  # body_start already past the \n
    return fmt, elements, body_start


class _Reader:
    r"""Sequential access to the values of an ASCII or binary body."""

    def __init__(self, fmt: str, raw: bytes, body_start: int) -> None:
        self.ascii = fmt == "ascii"
        self.endian = ">" if fmt == "binary_big_endian" else "<"
        if self.ascii:
            self.tokens = np.array(raw[body_start:].split(), dtype=np.float64)
        else:
            self.raw = raw
        self.pos = body_start if not self.ascii else 0

    def read(self, count: int, fields: list[_Field]) -> NDArray[Any]:
        r"""Read ``count`` rows of a numpy structured dtype ``fields`` (ASCII: all scalars)."""
        dtype = np.dtype(
            [
                (n, self.endian + t, s) if s else (n, self.endian + t)
                for n, t, s in fields
            ]
        )
        if self.ascii:
            width = sum(int(np.prod(s)) if s else 1 for _, _, s in fields)
            block = self.tokens[self.pos : self.pos + count * width]
            self.pos += count * width
            if block.size < count * width:
                raise ValueError("The PLY file is truncated")
            block = block.reshape(count, width)
            out: NDArray[Any] = np.empty(count, dtype=dtype)  # a structured array
            column = 0
            for name, _, shape in fields:
                w = int(np.prod(shape)) if shape else 1
                out[name] = block[:, column : column + w].reshape(
                    (count,) + (shape or ())
                )
                column += w
            return out
        size = dtype.itemsize * count
        if self.pos + size > len(self.raw):
            raise ValueError("The PLY file is truncated")
        out = np.frombuffer(self.raw, dtype=dtype, count=count, offset=self.pos)
        self.pos += size
        return out

    def peek_value(self, type_: str) -> Any:
        if self.ascii:
            return self.tokens[self.pos]
        return np.frombuffer(
            self.raw, dtype=self.endian + type_, count=1, offset=self.pos
        )[0]


def _read_element(reader: _Reader, element: _Element) -> _ElementValues:
    r"""Return ``{name: array}`` for one element; list properties give ``(counts, values)``."""
    count, props = element["count"], element["props"]
    if count == 0:
        return {
            n: (np.empty(0, dtype=np.int64), np.empty(0))
            if k == "list"
            else np.empty(0)
            for n, k, _, _ in props
        }
    if not any(kind == "list" for _, kind, _, _ in props):
        scalar_fields: list[_Field] = [(n, t, None) for n, _, t, _ in props]
        rows = reader.read(count, scalar_fields)
        return {n: rows[n] for n, _, _, _ in props}
    # lists: assume every row has the sizes of the first one, verify, else go row by row
    start = reader.pos
    row = _read_rows_slow(reader, element, 1)
    sizes = {n: len(row[n][1]) for n, kind, _, _ in props if kind == "list"}
    reader.pos = start
    fields: list[_Field] = []
    for name, kind, type_, count_type in props:
        if kind == "list":
            if reader.ascii:
                fields.append((name + "#n", "f8", None))
                fields.append((name, "f8", (sizes[name],)))
            else:
                assert count_type is not None  # lists have a count type
                fields.append((name + "#n", count_type, None))
                fields.append((name, type_, (sizes[name],)))
        else:
            fields.append((name, "f8" if reader.ascii else type_, None))
    try:
        rows = reader.read(count, fields)
        if all(
            (rows[n + "#n"] == sizes[n]).all()
            for n, kind, _, _ in props
            if kind == "list"
        ):
            out: _ElementValues = {}
            for name, kind, _, _ in props:
                if kind == "list":
                    out[name] = (
                        np.full(count, sizes[name], dtype=np.int64),
                        rows[name].reshape(-1),
                    )
                else:
                    out[name] = rows[name]
            return out
    except ValueError:
        pass
    reader.pos = start
    parsed = _read_rows_slow(reader, element, count)
    return parsed


def _read_rows_slow(reader: _Reader, element: _Element, count: int) -> _ElementValues:
    r"""Row by row, for lists with varying lengths."""
    props = element["props"]
    scalars: dict[str, list[Any]] = {n: [] for n, k, _, _ in props if k == "scalar"}
    counts: dict[str, list[int]] = {n: [] for n, k, _, _ in props if k == "list"}
    values: dict[str, list[NDArray[Any]]] = {
        n: [] for n, k, _, _ in props if k == "list"
    }
    for _ in range(count):
        for name, kind, type_, count_type in props:
            if kind == "scalar":
                scalars[name].append(_take(reader, type_, 1)[0])
            else:
                assert count_type is not None  # lists have a count type
                n = int(_take(reader, count_type, 1)[0])
                counts[name].append(n)
                values[name].append(_take(reader, type_, n))
    out: _ElementValues = {n: np.array(v) for n, v in scalars.items()}
    for name in counts:
        flat = np.concatenate(values[name]) if values[name] else np.empty(0)
        out[name] = (np.array(counts[name], dtype=np.int64), flat)
    return out


def _take(reader: _Reader, type_: str, n: int) -> NDArray[Any]:
    if reader.ascii:
        out = reader.tokens[reader.pos : reader.pos + n]
        reader.pos += n
        if len(out) < n:
            raise ValueError("The PLY file is truncated")
        return out
    dtype = np.dtype(reader.endian + type_)
    if reader.pos + n * dtype.itemsize > len(reader.raw):
        raise ValueError("The PLY file is truncated")
    out = np.frombuffer(reader.raw, dtype=dtype, count=n, offset=reader.pos)
    reader.pos += n * dtype.itemsize
    return out


class _SamePoints:
    r"""The points that share one texture coordinate, searchable by position.

    VTK scans them in insertion order for the first whose position is within ``tol`` of the
    query in every coordinate. A grid with cells of size ``tol`` finds the same one without
    scanning them all: candidates are in the 27 cells around the query, the earliest wins.
    Non-finite positions never match anything (the comparison with them is always false).
    """

    def __init__(self, tol: float) -> None:
        self.tol = tol
        self.size = 0
        self.cells: dict[tuple[int, ...], list[tuple[int, int, Sequence[Any]]]] = {}

    def _cell(self, position: Sequence[Any]) -> tuple[int, ...] | None:
        if not all(map(math.isfinite, position)):
            return None
        return tuple(math.floor(c / self.tol) for c in position)

    def add(self, index: int, position: Sequence[Any]) -> None:
        cell = self._cell(position)
        if cell is not None:
            self.cells.setdefault(cell, []).append((self.size, index, position))
        self.size += 1

    def first_within_tolerance(self, position: Sequence[Any]) -> int | None:
        cell = self._cell(position)
        if cell is None:
            return None
        best = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for order, index, other in self.cells.get(
                        (cell[0] + dx, cell[1] + dy, cell[2] + dz), ()
                    ):
                        if (best is None or order < best[0]) and all(
                            abs(a - b) < self.tol for a, b in zip(position, other)
                        ):
                            best = (order, index)
        return None if best is None else best[1]


def _duplicate_for_face_texture(
    points: NDArray[Any],
    colours: NDArray[Any] | None,
    counts: NDArray[Any],
    connectivity: NDArray[Any],
    tex_counts: NDArray[Any],
    tex_values: NDArray[Any],
) -> tuple[NDArray[Any], NDArray[Any] | None, NDArray[Any], NDArray[Any]]:
    r"""``vtkPLYReader``'s handling of per-face (wedge) texture coordinates.

    A vertex can have only one texture coordinate in VTK, so whenever a face gives a vertex
    a different one, the vertex is duplicated (once per distinct texture coordinate).
    """
    tol = 1e-6
    n = len(points)
    positions = [tuple(p) for p in points.astype(np.float64)]
    tex = [(-1.0, -1.0)] * n
    colour_rows = None if colours is None else list(colours)
    seen: dict[tuple[float, float], int] = {}  # texture coordinate -> index into groups
    groups: list[_SamePoints] = []  # the points that have that texture coordinate
    connectivity = connectivity.copy()
    start = tex_start = 0
    for count, n_tex in zip(counts, tex_counts):
        verts = connectivity[start : start + count].copy()
        if n_tex == 2 * count:
            for k in range(count):
                new = (
                    float(np.float32(tex_values[tex_start + 2 * k])),
                    float(np.float32(tex_values[tex_start + 2 * k + 1])),
                )
                v = int(verts[k])
                current = tex[v]
                if current[0] == -1.0:
                    tex[v] = new
                    ti = seen.setdefault(new, len(seen))
                    if ti == len(groups):
                        groups.append(_SamePoints(tol))
                    groups[ti].add(v, positions[v])
                elif abs(current[0] - new[0]) >= tol or abs(current[1] - new[1]) >= tol:
                    ti = seen.setdefault(new, len(seen))
                    if ti == len(groups):
                        groups.append(_SamePoints(tol))
                    same = groups[ti].first_within_tolerance(positions[v])
                    if same is not None:
                        verts[k] = same
                    else:
                        positions.append(positions[v])
                        tex.append(new)
                        if colour_rows is not None:
                            colour_rows.append(colour_rows[v])
                        dp = len(positions) - 1
                        groups[ti].add(dp, positions[dp])
                        verts[k] = dp
            connectivity[start : start + count] = verts
        start += count
        tex_start += n_tex
    out_points = np.array(positions, dtype=np.float32).reshape(-1, 3)
    out_colours = (
        None if colour_rows is None else np.array(colour_rows, dtype=np.float64)
    )
    return out_points, out_colours, np.array(tex, dtype=np.float32), connectivity


def read_ply(path: Path) -> PlyData:
    r"""Read a PLY file.

    Returns
    -------
    data : `PlyData`
    """
    with open(str(path), "rb") as f:
        raw = f.read()
    fmt, elements, body_start = _parse_header(raw)
    reader = _Reader(fmt, raw, body_start)
    vertex: _ElementValues | None = None
    faces: _ElementValues | None = None
    for element in elements:
        values = _read_element(reader, element)
        if element["name"] == "vertex":
            vertex = values
        elif element["name"] == "face":
            faces = values
    if vertex is None or not all(k in vertex for k in "xyz"):
        raise ValueError("Cannot read geometry: no vertex x, y, z")

    points = np.stack([vertex[k] for k in "xyz"], axis=1).astype(np.float32)

    tcoords = None
    for u, v in (("u", "v"), ("texture_u", "texture_v"), ("s", "t")):
        if u in vertex and v in vertex:
            tcoords = np.stack([vertex[u], vertex[v]], axis=1).astype(np.float32)
            break

    colours = None
    for names in (
        ("red", "green", "blue"),
        ("diffuse_red", "diffuse_green", "diffuse_blue"),
    ):
        if all(n in vertex for n in names):
            channels = [vertex[n] for n in names]
            if "alpha" in vertex:
                channels.append(vertex["alpha"])
            # colours in [0, 1]: integer channels over their maximum (255 for uchar), float channels as they are
            # (casting them to uint8 first, as before, left float colours nearly black)
            stacked = np.stack(channels, axis=1)
            if np.issubdtype(stacked.dtype, np.integer):
                colours = stacked / float(np.iinfo(stacked.dtype).max)
            else:
                colours = stacked.astype(np.float64)
            break

    counts = np.empty(0, dtype=np.int64)
    connectivity = np.empty(0, dtype=np.int64)
    face_tex = None
    if faces is not None:
        for name in ("vertex_indices", "vertex_index"):
            if name in faces:
                counts, connectivity = faces[name]
                connectivity = connectivity.astype(np.int64)
                break
        if tcoords is None and "texcoord" in faces:
            face_tex = faces["texcoord"]
    if len(connectivity) and (
        connectivity.min() < 0 or connectivity.max() >= len(points)
    ):
        raise ValueError("A face refers to a vertex that does not exist")
    counts = np.asarray(counts, dtype=np.int64)
    if face_tex is not None:
        points, colours, tcoords, connectivity = _duplicate_for_face_texture(
            points, colours, counts, connectivity, face_tex[0], face_tex[1]
        )
    return PlyData(points, tcoords, colours, counts, connectivity)
