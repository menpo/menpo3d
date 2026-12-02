from __future__ import annotations

from typing import TYPE_CHECKING

from menpo.io.output.extensions import ljson_exporter
from .mesh import obj_exporter, ply_exporter


if TYPE_CHECKING:
    from menpo.io.types import Exporter, Exporters

landmark_types: Exporters = {".ljson": ljson_exporter}

mesh_types_buffer_support: Exporters = {".obj": obj_exporter}

mesh_types_paths_only: Exporters = {".ply": ply_exporter}

mesh_types: dict[str, Exporter] = {}
mesh_types.update(mesh_types_buffer_support)
mesh_types.update(mesh_types_paths_only)
