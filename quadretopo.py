"""quadretopo.py — one interface over the quad remeshers of this repository.

    import quadretopo
    result = quadretopo.remesh("model.glb", engine="quadwild", target_quads=5000)

The engines are QuadWild (``pyquadwild``) and openclare (``pyopenclare``).
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import trimesh

from pyopenclare import OpenClare, OpenClareError
from pyquadwild import QuadWild, QuadWildError

log = logging.getLogger(__name__)

__all__ = ["QuadMesh", "RemeshError", "RemeshResult", "engines", "remesh", "scene_parts"]

_ENGINES = {"quadwild": QuadWild, "openclare": OpenClare}
_MIN_QUADS_PER_PART = 50

MeshInput = Union[str, Path, trimesh.Trimesh, trimesh.Scene]


class RemeshError(RuntimeError):
    """Raised when nothing could be remeshed: wrong engine, no geometry, or every part failed."""


@dataclass
class QuadMesh:
    vertices: np.ndarray  # (n, 3) float64
    faces: np.ndarray     # (m, 4) int64; a triangle ends with -1

    def to_trimesh(self) -> trimesh.Trimesh:
        """The same surface in triangles, each face cut in a fan from its first corner."""
        fans = [self.faces[:, [0, i, i + 1]] for i in range(1, self.faces.shape[1] - 1)]
        triangles = np.stack(fans, axis=1).reshape(-1, 3)
        return trimesh.Trimesh(self.vertices, triangles[triangles[:, 2] >= 0], process=False)


@dataclass
class RemeshResult:
    """What became of each part, by name."""

    parts: dict[str, QuadMesh]
    failed: dict[str, str]   # why the part could not be remeshed
    targets: dict[str, int]  # quads asked for; 0: left to the engine


def engines() -> dict[str, Optional[str]]:
    """Every engine, with None if it can be used on this machine or the reason why not."""
    reasons = {}
    for name, engine in _ENGINES.items():
        try:
            engine()
            reasons[name] = None
        except (QuadWildError, OpenClareError) as exc:
            reasons[name] = str(exc)
    return reasons


def scene_parts(
    mesh: MeshInput, merge: bool = False, target_quads: Optional[int] = None,
) -> list[tuple[str, trimesh.Trimesh, int]]:
    """Split *mesh* into (name, mesh in world space, quad target), the same for every engine.

    A part is a node of the scene that has triangles; a lone Trimesh, or the whole
    scene with *merge*, is one part named "mesh".  The target is shared between the
    parts by face count; None asks for as many quads as each part has triangles, and
    0 leaves the density to the engine.
    """
    if isinstance(mesh, (str, Path)):
        scene = trimesh.load(mesh, force="scene")
    elif isinstance(mesh, trimesh.Trimesh):
        scene = trimesh.Scene({"mesh": mesh})
    else:
        scene = mesh
    parts = []
    for node in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node]
        geom = scene.geometry[geom_name]
        if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
            parts.append((node, geom.copy(include_visual=False).apply_transform(transform)))
    if not parts:
        raise RemeshError("No triangle geometry in the input")
    if merge:
        parts = [("mesh", trimesh.util.concatenate([part for _, part in parts]))]
    total = sum(len(part.faces) for _, part in parts)
    if target_quads is None:
        target_quads = total
    return [
        (name, part, max(_MIN_QUADS_PER_PART, round(target_quads * len(part.faces) / total)) if target_quads > 0 else 0)
        for name, part in parts
    ]


def remesh(
    mesh: MeshInput,
    engine: str = "quadwild",
    target_quads: Optional[int] = None,
    *,
    merge: bool = False,
    workers: int = 1,
    timeout: Optional[float] = None,
    **engine_options,
) -> RemeshResult:
    """Remesh *mesh* into quads, part by part: one that fails is reported, the others are kept.

    Parameters
    ----------
    mesh:
        A file path, a :class:`trimesh.Trimesh` or a :class:`trimesh.Scene`.
    engine:
        ``"quadwild"`` or ``"openclare"``; see :func:`engines`.
    target_quads, merge:
        See :func:`scene_parts`.
    workers:
        How many parts are remeshed at once, each in its own child process.
    timeout:
        Seconds allowed for each part.  No limit by default.
    engine_options:
        Passed to the engine: see ``QuadWild.remesh`` and ``OpenClare.remesh``.

    Raises
    ------
    RemeshError
        If the engine is unknown or not available, if there is no triangle to
        remesh, or if every part failed.
    """
    if engine not in _ENGINES:
        raise RemeshError(f"Unknown engine: {engine} (choose from {', '.join(_ENGINES)})")
    try:
        remesher = _ENGINES[engine]()
    except (QuadWildError, OpenClareError) as exc:
        raise RemeshError(str(exc)) from exc
    parts = scene_parts(mesh, merge, target_quads)
    if engine == "quadwild":
        engine_options = dict(output_format="arrays", **engine_options)  # the only format that keeps the quads

    def remesh_part(part: tuple[str, trimesh.Trimesh, int]) -> Union[QuadMesh, str]:
        name, part_mesh, target = part
        try:
            vertices, faces = remesher.remesh(
                part_mesh, target_quad_count=target or None, timeout=timeout, **engine_options,
            )
        except (QuadWildError, OpenClareError) as exc:
            log.warning("[%s] part %s failed: %s", engine, name, exc)
            return str(exc)
        return QuadMesh(vertices, _mark_padding(faces))

    with ThreadPoolExecutor(workers) as pool:  # the work is done by child processes
        outcomes = dict(zip([name for name, _, _ in parts], pool.map(remesh_part, parts)))
    failed = {name: outcome for name, outcome in outcomes.items() if isinstance(outcome, str)}
    if len(failed) == len(parts):
        name, reason = next(iter(failed.items()))
        raise RemeshError(f"{engine} failed on every part. {name}: {reason}")
    return RemeshResult(
        parts={name: outcome for name, outcome in outcomes.items() if name not in failed},
        failed=failed,
        targets={name: target for name, _, target in parts},
    )


def _mark_padding(faces: np.ndarray) -> np.ndarray:
    """Replace the repeats of the last index that fill the row of a shorter face by -1."""
    marked = faces.copy()
    for column in range(faces.shape[1] - 1, 0, -1):
        # Everything from the previous column to the end is the same index.
        marked[(faces[:, column - 1:] == faces[:, -1:]).all(axis=1), column] = -1
    return marked
