"""quadwild.py — Standalone Python wrapper for QuadWild + Bi-MDF quad-remesher.

Exposes a single class :class:`QuadWild` with one public method:

* ``__init__``  — configure paths to shared libraries and config files.
* ``remesh``    — run the full quad-remeshing pipeline on any trimesh-compatible
  mesh or scene.  The *output_format* parameter controls the return type:
  ``"scene"`` (default), ``"mesh"``, or ``"arrays"``.

The C++ pipeline (three stages)
--------------------------------
1. ``remeshAndField2``  — optional decimation / repair + cross-field computation.
2. ``trace2``           — field tracing and splitting into patches.
3. ``quadPatches``      — ILP-based quadrangulation + optional smoothing.

They run in a child process (see ``_stages.py``): a crash of the C++ code raises
:class:`QuadWildError` instead of taking the caller down, and what it prints goes
to this module's DEBUG log.

All intermediate files are written to a private ``tempfile.mkdtemp`` directory
that is cleaned up automatically, even on failure.

Dependencies
------------
* trimesh  ≥ 4.0
* numpy    ≥ 1.24
* scipy    ≥ 1.10  (used internally by trimesh for some mesh-repair operations)
* pymeshlab          (mesh repair before stage 1)
"""

from __future__ import annotations

import enum
import json
import logging
import math
import shutil
import subprocess
import sys
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Literal, Optional, Union, overload

import numpy as np
import trimesh

try:  # here and not where it is used: first imported by a worker thread, it aborts the process at exit
    import pymeshlab
except ImportError:
    pymeshlab = None

from . import _stages

log = logging.getLogger(__name__)

__all__ = ["QuadWild", "QuadWildError", "ILPMethod", "FlowConfig", "SatsumaConfig"]


# ---------------------------------------------------------------------------
# Public enums
# ---------------------------------------------------------------------------
class ILPMethod(enum.IntEnum):
    """ILP solver variant for stage-3 quadrangulation."""
    LEASTSQUARES = 1
    ABS = 2


class FlowConfig(str, enum.Enum):
    """Flow-solver configuration preset (path relative to *config_dir*)."""
    SIMPLE = "main_config/flow_virtual_simple.json"
    HALF   = "main_config/flow_virtual_half.json"


class SatsumaConfig(str, enum.Enum):
    """Satsuma matching configuration preset (path relative to *config_dir*)."""
    DEFAULT    = "satsuma/default.json"
    MST        = "satsuma/approx-mst.json"
    ROUND2EVEN = "satsuma/approx-round2even.json"
    SYMMDC     = "satsuma/approx-symmdc.json"
    EDGETHRU   = "satsuma/edgethru.json"
    LEMON      = "satsuma/lemon.json"
    NODETHRU   = "satsuma/nodethru.json"

# Minimum number of quads to allocate per geometry when distributing a global
# target_quad_count across a multi-geometry scene.
_MIN_QUADS_PER_PART: int = 50

# Shortest length allowed for the longest side of the mesh sent to the C++ stages:
# they exchange OBJ files with 6 decimals, so a smaller mesh is scaled up.
_MIN_SIZE: float = 0.1

# Copies kept in debug_dir, by suffix of the file in the working directory.
_DEBUG_FILES = {
    ".obj":                                    "00_input.obj",
    "_rem.obj":                                "02_remeshed.obj",
    "_rem_p0.obj":                             "03_traced.obj",
    "_rem_p0_0_quadrangulation.obj":           "04_quadrangulation.obj",
    "_rem_p0_0_quadrangulation_smooth.obj":    "05_quadrangulation_smooth.obj",
}

# ---------------------------------------------------------------------------
# Public exception
# ---------------------------------------------------------------------------
class QuadWildError(RuntimeError):
    """Raised when the QuadWild pipeline fails at any stage."""


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------
class QuadWild:
    """Standalone quad-remesher wrapping the QuadWild + Bi-MDF C++ libraries.

    Parameters
    ----------
    libs_dir:
        Directory containing the platform-appropriate shared libraries:

        * Linux   → ``liblib_quadwild.so``, ``liblib_quadpatches.so``
        * macOS   → ``liblib_quadwild.dylib``, ``liblib_quadpatches.dylib``
        * Windows → ``lib_quadwild.dll``, ``lib_quadpatches.dll``

        Defaults to the ``libs/`` folder alongside this file.

    config_dir:
        Directory containing the ``main_config/`` and ``satsuma/``
        sub-directories with the JSON solver-configuration files.
        Defaults to the ``config/`` folder alongside this file.

    Raises
    ------
    QuadWildError
        If a required library file or config file is not found on disk.
    """

    def __init__(
        self,
        libs_dir: Optional[Union[str, Path]] = None,
        config_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        here = Path(__file__).parent
        self._libs_dir   = Path(libs_dir)   if libs_dir   else here / "libs"
        self._config_dir = Path(config_dir) if config_dir else here / "config"

        for name in _stages.LIB_NAMES:
            if not (self._libs_dir / name).is_file():
                raise QuadWildError(f"QuadWild library not found: {self._libs_dir / name}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @overload
    def remesh(
        self,
        mesh: Union[str, Path, "trimesh.Trimesh", "trimesh.Scene"],
        *,
        output_format: Literal["scene"] = ...,
        **kwargs,
    ) -> "trimesh.Scene": ...

    @overload
    def remesh(
        self,
        mesh: Union[str, Path, "trimesh.Trimesh", "trimesh.Scene"],
        *,
        output_format: Literal["mesh"],
        **kwargs,
    ) -> "trimesh.Trimesh": ...

    @overload
    def remesh(
        self,
        mesh: Union[str, Path, "trimesh.Trimesh", "trimesh.Scene"],
        *,
        output_format: Literal["arrays"],
        **kwargs,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def remesh(
        self,
        mesh: Union[str, Path, "trimesh.Trimesh", "trimesh.Scene"],
        *,
        # ── Stage-1 (remeshAndField) ────────────────────────────────
        enable_preprocess: bool = True,
        enable_sharp: bool = True,
        sharp_angle: float = 35.0,
        sharp_seams: bool = False,
        # ── Stage-3 (quadPatches) ───────────────────────────────────
        enable_smoothing: bool = True,
        scale_factor: float = 1.0,
        target_quad_count: Optional[int] = None,
        fixed_chart_clusters: int = 0,
        # ILP objective
        alpha: float = 0.005,
        ilp_method: ILPMethod = ILPMethod.LEASTSQUARES,
        time_limit: int = 200,
        gap_limit: float = 0.0,
        minimum_gap: float = 0.4,
        isometry: bool = True,
        regularity_quads: bool = True,
        regularity_non_quads: bool = True,
        regularity_non_quads_weight: float = 0.9,
        align_singularities: bool = True,
        align_singularities_weight: float = 0.1,
        repeat_losing_iterations: bool = True,
        repeat_losing_quads: bool = False,
        repeat_losing_non_quads: bool = False,
        repeat_losing_align: bool = True,
        hard_parity_constraint: bool = True,
        # Solver config presets
        flow_config: FlowConfig = FlowConfig.SIMPLE,
        satsuma_config: SatsumaConfig = SatsumaConfig.LEMON,
        # Callback schedule (8-element lists; defaults are used when None)
        callback_time_limit: Optional[List[float]] = None,
        callback_gap_limit: Optional[List[float]] = None,
        # ── Processing strategy ────────────────────────────────────
        merge_geometries: bool = False,
        workers: int = 1,
        # Output format
        output_format: Literal["arrays", "mesh", "scene"] = "scene",
        # Safety net
        timeout: Optional[float] = None,
        # Diagnostics
        debug_dir: Optional[Union[str, Path]] = None,
    ) -> Union["trimesh.Scene", "trimesh.Trimesh", tuple[np.ndarray, np.ndarray]]:
        """Run the full QuadWild + Bi-MDF quad-remeshing pipeline.

        *output_format* controls the return type:

        * ``"scene"`` (default) — returns a :class:`trimesh.Scene`.  Multi-geometry
          inputs are processed per-geometry unless *merge_geometries* is ``True``.
        * ``"mesh"`` — returns a single :class:`trimesh.Trimesh`.  Multi-geometry
          inputs are always merged before processing.

        Trimesh only holds triangles: both split each quad in two.  Use
        ``"arrays"`` to keep the quads.

        * ``"arrays"`` — returns raw ``(vertices, faces)`` numpy arrays with
          quad faces preserved as 4-element rows.  Multi-geometry inputs are
          always merged before processing.

        Parameters
        ----------
        mesh:
            Input geometry — accepts a file path (str / Path), a
            :class:`trimesh.Trimesh`, or a :class:`trimesh.Scene`.
        enable_preprocess:
            Run QuadWild's built-in decimation, triangulation, and geometry
            repair (stage 1).  Disabling this skips straight to field
            computation on the raw mesh.
        enable_sharp:
            Generate a ``.sharp`` feature file from edges whose dihedral
            angle exceeds *sharp_angle* and from boundary edges.  These
            features steer the cross-field and improve edge flow in the
            output quad mesh.
        sharp_angle:
            Dihedral-angle threshold in **degrees**.  Edges above this value
            are marked as sharp features.  Default is ``35.0``.
        sharp_seams:
            Also mark the edges where the input has split vertices, whatever
            their angle: UV seams, hard normals, borders between touching parts.
            Off by default, as a UV seam rarely is a feature of the shape.
        enable_smoothing:
            Apply post-quadrangulation Laplacian smoothing (stage 3).
        scale_factor:
            Controls output quad density.  ``> 1`` → larger quads (lower
            poly-count); ``< 1`` → smaller quads (higher detail).  Ignored
            when *target_quad_count* is set.
        target_quad_count:
            If provided, overrides *scale_factor* with an automatically
            estimated value that targets approximately this many output quads.
            The estimate is based on the input face count and is best-effort;
            the actual count may differ due to ILP constraints and topology.
        fixed_chart_clusters:
            Force a fixed number of chart clusters.  ``0`` lets the solver
            decide automatically.
        alpha:
            Blend coefficient between isometry (``alpha``) and regularity
            (``1 − alpha``) in the ILP objective.  Default ``0.005``.
        ilp_method:
            ILP solver variant.  See :data:`ILPMethod` for accepted values.
        time_limit:
            Hard time limit in seconds for the ILP solver.
        gap_limit:
            ILP stops early when the optimality gap reaches this value.
            ``0.0`` disables early stopping.
        minimum_gap:
            The ILP must achieve at least this optimality gap.
        flow_config:
            Flow-solver preset.  See :data:`FlowConfig` for accepted values.
        satsuma_config:
            Satsuma matching preset.  See :data:`SatsumaConfig` for accepted
            values.
        callback_time_limit:
            8-element list of callback time checkpoints (seconds).  Uses a
            sensible default when *None*.
        callback_gap_limit:
            8-element list of gap thresholds corresponding to each callback
            checkpoint.  Uses a sensible default when *None*.
        workers:
            How many geometries of a scene are remeshed at the same time, each
            on one core with about 200 MB of memory.  The result does not
            depend on it.
        timeout:
            Seconds after which the three C++ stages are stopped and
            :class:`QuadWildError` is raised, for each geometry of a scene.
            No limit by default; *time_limit* only bounds the ILP solver.
        debug_dir:
            Optional path to a directory where **all intermediate pipeline
            files** are copied, also when a stage fails.  The directory is
            created if it does not exist.  A mesh smaller than 0.1 is scaled
            up in these files.

            Files saved (when they exist)::

                00_input.obj               — mesh sent to remeshAndField2
                01_sharp.sharp             — sharp-feature file
                02_remeshed.obj            — output of remeshAndField2
                03_traced.obj              — output of trace2
                04_quadrangulation.obj     — raw quadrangulation
                05_quadrangulation_smooth.obj — after Laplacian smoothing

            Known differences vs. QRemeshify (Blender addon)
            ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            Comparing these debug files with the corresponding files saved by
            QRemeshify can pinpoint why results diverge:

            * **Triangulation**: QRemeshify calls ``bmesh.ops.triangulate``
              (SHORT_EDGE / BEAUTY) before export.  This wrapper does *not*
              explicitly triangulate — it relies on the input mesh already
              being triangular.  Non-triangular input will produce different
              or broken ``remeshAndField2`` results.
            * **Sharp-edge sources**: QRemeshify marks edges as sharp when
              they are a dihedral crease, boundary, *UV seam*, *material
              boundary*, or *sculpt face-set boundary*.  This wrapper only
              uses dihedral angle and boundary, and seams with *sharp_seams*.
              The ``01_sharp.sharp`` file will therefore typically contain fewer
              entries than Blender's.
            * **Mesh cleanup**: uses PyMeshLab (if installed) or trimesh internally
              for non-manifold repairs and normal orientation before sending the
              mesh to C++. Blender's bmesh always produces a clean, consistently-wound mesh.

        Returns
        -------
        trimesh.Scene | trimesh.Trimesh | tuple[np.ndarray, np.ndarray]
            Depends on *output_format*:

            * ``"scene"`` → :class:`trimesh.Scene` (geometry key ``"mesh"``).
            * ``"mesh"``  → :class:`trimesh.Trimesh`.
            * ``"arrays"`` → ``(vertices, faces)`` numpy arrays.

        Raises
        ------
        QuadWildError
            If input validation fails or any pipeline stage fails.
        KeyError
            If an unsupported enum name is passed as a string.
        """
        # Coerce plain strings (e.g. from JSON) to enum members by name.
        if not isinstance(ilp_method, ILPMethod):
            ilp_method = ILPMethod[ilp_method]
        if not isinstance(flow_config, FlowConfig):
            flow_config = FlowConfig[flow_config]
        if not isinstance(satsuma_config, SatsumaConfig):
            satsuma_config = SatsumaConfig[satsuma_config]

        if debug_dir is not None:
            debug_dir = Path(debug_dir)
            debug_dir.mkdir(parents=True, exist_ok=True)

        _CB_LEN = 8
        cb_time = callback_time_limit or [3.0, 5.0, 10.0, 20.0, 30.0, 60.0, 90.0, 120.0]
        cb_gap  = callback_gap_limit  or [0.005, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.3]
        if len(cb_time) != _CB_LEN:
            raise QuadWildError(
                f"callback_time_limit must have exactly {_CB_LEN} elements, got {len(cb_time)}"
            )
        if len(cb_gap) != _CB_LEN:
            raise QuadWildError(
                f"callback_gap_limit must have exactly {_CB_LEN} elements, got {len(cb_gap)}"
            )

        config_paths = [self._config_dir / config.value for config in (flow_config, satsuma_config)]
        for path in config_paths:
            if not path.is_file():
                raise QuadWildError(f"Solver config file not found: {path}")

        pipeline_kwargs = dict(
            enable_preprocess=enable_preprocess,
            enable_sharp=enable_sharp,
            sharp_angle=sharp_angle,
            sharp_seams=sharp_seams,
            enable_smoothing=enable_smoothing,
            scale_factor=scale_factor,
            fixed_chart_clusters=fixed_chart_clusters,
            timeout=timeout,
            # Fields of the C++ QuadRetopology::Parameters. quadPatches sets the
            # smoothing iterations and feasibilityFix itself, and never reads resultSmoothing*.
            solver=dict(
                useFlowSolver=True,
                flow_config_filename=str(config_paths[0]),
                satsuma_config_filename=str(config_paths[1]),
                initialRemeshing=True,
                initialRemeshingEdgeFactor=1.0,
                reproject=True,
                splitConcaves=False,
                finalSmoothing=True,
                ilpMethod=ilp_method.value,
                alpha=alpha,
                isometry=isometry,
                regularityQuadrilaterals=regularity_quads,
                regularityNonQuadrilaterals=regularity_non_quads,
                regularityNonQuadrilateralsWeight=regularity_non_quads_weight,
                alignSingularities=align_singularities,
                alignSingularitiesWeight=align_singularities_weight,
                repeatLosingConstraintsIterations=repeat_losing_iterations,
                repeatLosingConstraintsQuads=repeat_losing_quads,
                repeatLosingConstraintsNonQuads=repeat_losing_non_quads,
                repeatLosingConstraintsAlign=repeat_losing_align,
                hardParityConstraint=hard_parity_constraint,
                timeLimit=time_limit,
                gapLimit=gap_limit,
                minimumGap=minimum_gap,
                callbackTimeLimit=list(cb_time),
                callbackGapLimit=list(cb_gap),
                doubletRemoval=True,
            ),
        )

        # Multi-geometry scene path (only for output_format="scene")
        if output_format == "scene":
            scene       = self._to_scene(mesh)
            geom_meshes = {k: v for k, v in scene.geometry.items() if isinstance(v, trimesh.Trimesh)}
            log.info(f"[remesh] Input scene has {len(geom_meshes)} geometries")
            if not merge_geometries and len(geom_meshes) > 1:
                return self._quadrangulate_scene(
                    scene,
                    target_quad_count=target_quad_count,
                    debug_dir=debug_dir,
                    workers=workers,
                    **pipeline_kwargs,
                )
            tri_mesh = self._to_mesh(scene)
        else:
            tri_mesh = self._to_mesh(mesh)

        verts, faces = self._quadrangulate_mesh(
            tri_mesh,
            target_quad_count=target_quad_count,
            debug_dir=debug_dir,
            **pipeline_kwargs,
        )
        if debug_dir is not None:
            log.info("[remesh]  intermediate files saved to %s", debug_dir)

        if output_format == "arrays":
            return verts, faces

        result_mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        if output_format == "scene":
            return trimesh.Scene({"mesh": result_mesh})
        return result_mesh

    # ------------------------------------------------------------------
    # Private — pipeline helpers
    # ------------------------------------------------------------------
    def _quadrangulate_scene(
        self,
        scene: "trimesh.Scene",
        *,
        target_quad_count: Optional[int],
        debug_dir: Optional[Path],
        workers: int,
        **pipeline_kwargs,
    ) -> "trimesh.Scene":
        """Process each :class:`trimesh.Trimesh` geometry in *scene*, *workers* at a time.

        *target_quad_count* is distributed proportionally across geometries by
        face count.  All other solver parameters are forwarded via
        *pipeline_kwargs* to :meth:`_quadrangulate_mesh`.
        """
        geom_meshes = {k: v for k, v in scene.geometry.items() if isinstance(v, trimesh.Trimesh)}

        total_verts = sum(len(g.vertices) for g in geom_meshes.values())
        total_faces = sum(len(g.faces) for g in geom_meshes.values())

        log.info(f"[_quadrangulate_scene]  geometries={len(geom_meshes)}  total_vertices={total_verts}  total_faces={total_faces}")

        # Skip geometries with zero faces — they can't be quad-remeshed.
        geom_meshes = {k: v for k, v in geom_meshes.items() if len(v.faces) > 0}
        if not geom_meshes:
            log.warning("[_quadrangulate_scene]  all geometries have zero faces — returning empty scene")
            return scene.copy()

        if target_quad_count is not None and target_quad_count > 0:
            per_geom_target: dict[str, Optional[int]] = {
                name: max(_MIN_QUADS_PER_PART, round(target_quad_count * len(geom.faces) / total_faces))
                for name, geom in geom_meshes.items()
            }
        else:
            per_geom_target = {name: None for name in geom_meshes}

        log.info(f"[_quadrangulate_scene] target_quad_count={target_quad_count} → per-geometry targets: {per_geom_target}")

        def _remesh_process(name: str, geom: "trimesh.Trimesh") -> tuple:
            nv, nf = len(geom.vertices), len(geom.faces)
            pv = 100.0 * nv / total_verts if total_verts > 0 else 0.0
            pf = 100.0 * nf / total_faces if total_faces > 0 else 0.0
            log.info(
                f"[_remesh_process] name={name} | vertices={nv} ({pv:.1f}%) | faces={nf} ({pf:.1f}%)"
            )
            geom_debug = (debug_dir / name) if debug_dir else None
            if geom_debug:
                geom_debug.mkdir(parents=True, exist_ok=True)
            v, f = self._quadrangulate_mesh(
                geom,
                target_quad_count=per_geom_target[name],
                debug_dir=geom_debug,
                **pipeline_kwargs,
            )
            result = trimesh.Trimesh(vertices=v, faces=f, process=False)
            log.info(f"[_remesh_process]  done  name={name}")
            if geom_debug:
                log.info(f"[_remesh_process]  name={name} files saved to {geom_debug}")
            return name, result

        with ThreadPoolExecutor(workers) as pool:  # the work is done by child processes
            remeshed = dict(pool.map(_remesh_process, geom_meshes, geom_meshes.values()))

        new_scene = scene.copy()
        new_scene.geometry.update(remeshed)
        return new_scene

    def _quadrangulate_mesh(
        self,
        mesh: "trimesh.Trimesh",
        *,
        target_quad_count: Optional[int],
        debug_dir: Optional[Path],
        enable_preprocess: bool,
        enable_sharp: bool,
        sharp_angle: float,
        sharp_seams: bool,
        enable_smoothing: bool,
        scale_factor: float,
        fixed_chart_clusters: int,
        timeout: Optional[float],
        solver: dict,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run the full three-stage C++ pipeline on a single :class:`trimesh.Trimesh`.

        Returns ``(vertices, faces)`` numpy arrays.  Quad faces remain as
        4-element rows.
        """
        if len(mesh.faces) == 0:
            raise QuadWildError("Input mesh has no faces")
        size = mesh.extents.max()
        if not np.isfinite(size) or size == 0:
            raise QuadWildError("Input mesh has no extent, or vertices that are not finite")
        scale = max(1.0, _MIN_SIZE / size)
        # Rounded as the OBJ will be, so that the repair merges what will be equal there.
        mesh = trimesh.Trimesh(np.round(mesh.vertices * scale, 6), mesh.faces, process=False)

        seams = self._boundary_positions(mesh) if enable_sharp and sharp_seams else None
        if enable_preprocess:
            mesh = self._repair(mesh)
        log.info(
            "[input]  vertices=%d  faces=%d  watertight=%s  target_quad_count=%s  scale_factor=%s",
            len(mesh.vertices), len(mesh.faces), mesh.is_watertight, target_quad_count, scale_factor,
        )

        with tempfile.TemporaryDirectory(prefix="quadwild_") as tmp:
            base = str(Path(tmp) / "mesh")
            self._export_obj(mesh, base + ".obj")
            if enable_sharp:
                n_sharp = self._export_sharp(
                    mesh, base + "_rem.sharp", sharp_angle, pre_merge_boundary_positions=seams,
                )
                log.info("[sharp]  %d sharp edges (angle threshold %.1f°)", n_sharp, sharp_angle)
                if debug_dir:
                    shutil.copy2(base + "_rem.sharp", debug_dir / "01_sharp.sharp")  # stage 1 overwrites it
            try:
                self._run_stages(dict(
                    libs_dir=str(self._libs_dir.resolve()),
                    base=base,
                    stage1=dict(
                        remesh=enable_preprocess, sharpAngle=sharp_angle if enable_sharp else -1.0, hasFeature=enable_sharp,
                    ),
                    target_quad_count=target_quad_count,
                    scale_factor=scale_factor,
                    fixed_chart_clusters=fixed_chart_clusters,
                    enable_smoothing=enable_smoothing,
                    timeout=timeout,
                    solver=solver,
                ))
                result = base + "_rem_p0_0_quadrangulation" + ("_smooth.obj" if enable_smoothing else ".obj")
                vertices, faces = self._import_obj(result)
            finally:
                if debug_dir:
                    for suffix, name in _DEBUG_FILES.items():
                        if Path(base + suffix).is_file():
                            shutil.copy2(base + suffix, debug_dir / name)

        log.info("[done]  vertices=%d  faces=%d", len(vertices), len(faces))
        return vertices / scale, faces

    @staticmethod
    def _run_stages(job: dict) -> None:
        """Run the C++ stages in a child process; raise :class:`QuadWildError` with its last lines if it fails."""
        tail = deque(maxlen=5)
        with subprocess.Popen(
            [sys.executable, "-I", _stages.__file__, json.dumps(job, default=float)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
        ) as child:
            for line in child.stdout:
                log.debug("[C++] %s", line.rstrip())
                tail.append(line.strip())
        if any(line.startswith("Timeout (") for line in tail):  # printed by faulthandler
            raise QuadWildError(f"The C++ pipeline did not finish within {job['timeout']} s")
        if child.returncode != 0:
            raise QuadWildError(f"The C++ pipeline stopped with code {child.returncode}: {' | '.join(tail)}")

    # ------------------------------------------------------------------
    # Private — mesh preparation
    # ------------------------------------------------------------------
    @staticmethod
    def _boundary_positions(mesh: "trimesh.Trimesh") -> set:
        """The open edges of *mesh*, each as the positions of its two ends."""
        counts = np.bincount(mesh.edges_unique_inverse, minlength=len(mesh.edges_unique))
        ends = mesh.vertices[mesh.edges_unique[counts == 1]].tolist()
        return {frozenset((tuple(a), tuple(b))) for a, b in ends}

    @staticmethod
    def _repair(mesh: "trimesh.Trimesh") -> "trimesh.Trimesh":
        """Merge, clean and orient the mesh with PyMeshLab, or with trimesh if it cannot."""
        try:
            if pymeshlab is None:
                raise ImportError("it is not installed")
            ms = pymeshlab.MeshSet()
            ms.add_mesh(pymeshlab.Mesh(vertex_matrix=mesh.vertices, face_matrix=mesh.faces))
            for name in ("meshing_remove_duplicate_vertices",
                         "meshing_remove_duplicate_faces",
                         "meshing_remove_null_faces",
                         "meshing_repair_non_manifold_edges",
                         "meshing_repair_non_manifold_vertices",
                         "meshing_re_orient_faces_coherently"):
                ms.apply_filter(name)
            repaired = ms.current_mesh()
            return trimesh.Trimesh(repaired.vertex_matrix(), repaired.face_matrix(), process=False)
        except Exception as exc:  # not installed, or a filter that refuses the mesh
            log.warning("[repair]  falling back to trimesh, PyMeshLab failed: %s", exc)
        mesh.merge_vertices()
        mesh.update_faces(mesh.nondegenerate_faces() & mesh.unique_faces())
        mesh.remove_unreferenced_vertices()
        trimesh.repair.fix_normals(mesh)
        return mesh

    # ------------------------------------------------------------------
    # Private — helpers
    # ------------------------------------------------------------------
    def _to_scene(
        self, 
        mesh: Union[str, Path, "trimesh.Trimesh", "trimesh.Scene"]
    ) -> "trimesh.Scene":
        """Normalise any supported input type to a trimesh.Scene."""
        if isinstance(mesh, (Path, str)):
            return trimesh.load(mesh, force='scene', process=False, merge_primitives=False, skip_materials=False, maintain_order=True)
        elif isinstance(mesh, trimesh.Scene):
            return mesh
        elif isinstance(mesh, trimesh.Trimesh):
            return trimesh.Scene(mesh)
        else:
            raise TypeError(f"Input must be a file path, Trimesh, or Scene; got {type(mesh)}")

    def _to_mesh(
        self,
        mesh: Union[str, Path, "trimesh.Trimesh", "trimesh.Scene"],
    ) -> "trimesh.Trimesh":
        """Flatten any supported input type to a single :class:`trimesh.Trimesh`.

        Accepts a file path (``str`` / ``Path``), a :class:`trimesh.Trimesh`,
        or a :class:`trimesh.Scene`.  For scenes and scene files, all Trimesh
        geometries are concatenated with their scene-graph transforms baked in.
        """
        if isinstance(mesh, trimesh.Trimesh):
            return mesh
        elif isinstance(mesh, (Path, str)):
            loaded = trimesh.load(mesh, force='mesh', process=False)
            if isinstance(loaded, trimesh.Trimesh):
                return loaded
            elif isinstance(loaded, trimesh.Scene):
                if len(loaded.geometry) == 0:
                    raise ValueError("No geometry found in the scene.")
                # Use to_geometry() to correctly bake in transforms from the scene graph
                return loaded.to_geometry() if hasattr(loaded, 'to_geometry') else loaded.dump(concatenate=True)
            else:
                raise TypeError(f"Loaded object is neither a Trimesh nor a Scene: {type(loaded)}")
        elif isinstance(mesh, trimesh.Scene):
            if len(mesh.geometry) == 0:
                raise ValueError("No geometry found in the scene.")
            # Use to_geometry() to correctly bake in transforms from the scene graph
            return mesh.to_geometry() if hasattr(mesh, 'to_geometry') else mesh.dump(concatenate=True)
        elif mesh is None:
            raise ValueError("Input cannot be None")
        else:
            raise TypeError(f"Input must be a Trimesh, Scene, or file path; got {type(mesh)}")

    # ------------------------------------------------------------------
    # Private — IO helpers
    # ------------------------------------------------------------------
    def _import_obj(
        self,
        obj_path: str,
        output_format: Literal["mesh", "arrays"] = "arrays",
    ) -> Union["trimesh.Trimesh", tuple[np.ndarray, np.ndarray]]:
        """Parse an OBJ file and return either raw arrays or a :class:`trimesh.Trimesh`.

        Faces are returned as-is (quads remain as 4-element rows when
        *output_format* is ``"arrays"``).  Pass ``output_format="mesh"`` to get a
        :class:`trimesh.Trimesh` instead (trimesh will triangulate quads).
        """
        if not Path(obj_path).is_file():
            raise QuadWildError(f"Expected output file not found: {obj_path}")
        with open(obj_path, encoding="utf-8") as fh:
            tokens_by_line = [t for line in fh if (t := line.split())]
        verts = [[float(x) for x in t[1:4]] for t in tokens_by_line if t[0] == "v"]
        faces = [[int(tok.split("/")[0]) - 1 for tok in t[1:]] for t in tokens_by_line if t[0] == "f"]
        v = np.array(verts, dtype=np.float64)

        if output_format == "mesh":
            # Triangulate quads (and n-gons) so trimesh gets a uniform Nx3 array.
            tris = [
                [face[0], face[i], face[i + 1]]
                for face in faces
                for i in range(1, len(face) - 1)
            ]
            return trimesh.Trimesh(
                vertices=v,
                faces=np.array(tris, dtype=np.int64),
                process=False,
            )

        # "arrays" — preserve quads; pad shorter faces so the array is rectangular.
        face_lengths = {len(face) for face in faces}
        if len(face_lengths) <= 1:
            f = np.array(faces, dtype=np.int64)
        else:
            max_len = max(face_lengths)
            f = np.array(
                [face + [face[-1]] * (max_len - len(face)) for face in faces],
                dtype=np.int64,
            )
        return v, f

    def _export_obj(
        self,
        mesh: Union["trimesh.Trimesh", tuple[np.ndarray, np.ndarray]],
        obj_path: str,
    ) -> None:
        """Write a minimal OBJ file with per-face normals.

        *mesh* may be a :class:`trimesh.Trimesh` **or** a
        ``(vertices, faces)`` tuple of numpy arrays.  When raw arrays are
        supplied, per-face normals are computed from the first three vertices
        of each polygon.

        Format::

            v  x y z          (one vertex per line)
            vn nx ny nz       (one face-normal per line, 1-indexed from faces)
            f  vi//ni vi//ni vi//ni   (vertex index // normal index, 1-based)

        This is the exact format consumed by ``remeshAndField2``.
        """
        if isinstance(mesh, trimesh.Trimesh):
            verts, faces, normals = mesh.vertices, mesh.faces, mesh.face_normals
        else:
            verts, faces = mesh
            v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
            normals = np.cross(v1 - v0, v2 - v0)
            lens = np.linalg.norm(normals, axis=1, keepdims=True)
            normals = normals / np.maximum(lens, 1e-10)
        with open(obj_path, "w", encoding="utf-8") as f:
            f.write("# OBJ file\n")
            f.writelines(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n" for v in verts)
            f.writelines(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n" for n in normals)
            f.writelines(
                f"f {' '.join(f'{int(vi) + 1}//{fi + 1}' for vi in face)}\n"
                for fi, face in enumerate(faces)
            )

    def _export_sharp(
        self,
        mesh: "trimesh.Trimesh",
        sharp_path: str,
        sharp_angle: float,
        *,
        pre_merge_boundary_positions: Optional[set] = None,
    ) -> int:
        """Write the ``.sharp`` feature file consumed by ``remeshAndField2``.

        File format::

            <count>
            <convexity>,<face_index>,<edge_index_in_face>
            ...

        *edge_index_in_face* is the 0-based position of the edge in the face's
        local edge list, following trimesh's adjacency edge ordering:

        * 0 → vertices 0–1 of the face
        * 1 → vertices 1–2 of the face
        * 2 → vertices 0–2 of the face

        Returns the number of sharp edges written.
        """
        if mesh.faces.shape[1] != 3:
            raise QuadWildError("_export_sharp requires a triangulated mesh")

        def edge_in_face(face, ev):
            ev_set = frozenset(ev)
            for i, (a, b) in enumerate(
                ((face[0], face[1]), (face[1], face[2]), (face[0], face[2])),
            ):
                if frozenset((a, b)) == ev_set:
                    return i
            return -1

        def edge_convexity(fi0, fi1):
            n0, c0, c1 = mesh.face_normals[fi0], mesh.triangles_center[fi0], mesh.triangles_center[fi1]
            return 1 if float(np.dot(n0, c1 - c0)) < 0.0 else 0

        threshold_rad = math.radians(sharp_angle)
        entries = []
        added   = set()

        adj        = mesh.face_adjacency
        adj_edges  = mesh.face_adjacency_edges
        adj_angles = mesh.face_adjacency_angles

        for k in np.where(adj_angles > threshold_rad)[0]:
            fi0      = int(adj[k, 0])
            fi1      = int(adj[k, 1])
            ev       = (int(adj_edges[k, 0]), int(adj_edges[k, 1]))
            ei_local = edge_in_face(mesh.faces[fi0], ev)
            if ei_local < 0:
                continue
            entries.append((edge_convexity(fi0, fi1), fi0, ei_local))
            added.add((fi0, ei_local))

        if pre_merge_boundary_positions:
            verts_rounded = np.round(mesh.vertices, decimals=6)
            n_uv = 0
            for k in range(len(adj)):
                pos_pair = frozenset((
                    tuple(verts_rounded[int(adj_edges[k, 0])]),
                    tuple(verts_rounded[int(adj_edges[k, 1])]),
                ))
                if pos_pair not in pre_merge_boundary_positions:
                    continue
                fi0      = int(adj[k, 0])
                fi1      = int(adj[k, 1])
                ev       = (int(adj_edges[k, 0]), int(adj_edges[k, 1]))
                ei_local = edge_in_face(mesh.faces[fi0], ev)
                if ei_local < 0 or (fi0, ei_local) in added:
                    continue
                entries.append((edge_convexity(fi0, fi1), fi0, ei_local))
                added.add((fi0, ei_local))
                n_uv += 1
            if n_uv:
                log.info("[sharp]  UV seam edges added: %d", n_uv)

        n_faces     = len(mesh.faces)
        unique_inv  = mesh.edges_unique_inverse
        edge_counts = np.bincount(unique_inv, minlength=len(mesh.edges_unique))
        is_boundary = edge_counts[unique_inv] == 1

        face_idxs  = np.repeat(np.arange(n_faces), 3)
        local_idxs = np.tile(np.arange(3), n_faces)
        entries.extend(
            (1, fi, ei)
            for fi, ei in zip(face_idxs[is_boundary].tolist(), local_idxs[is_boundary].tolist())
            if (fi, ei) not in added
        )

        with open(sharp_path, "w", encoding="utf-8") as f:
            f.write(f"{len(entries)}\n")
            f.writelines(f"{c},{fi},{ei}\n" for c, fi, ei in entries)
        return len(entries)
