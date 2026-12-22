"""A named, placed mesh shared by loading and validation."""
from dataclasses import dataclass

import trimesh


@dataclass(frozen=True)
class MeshObject:
    name: str
    mesh: trimesh.Trimesh
