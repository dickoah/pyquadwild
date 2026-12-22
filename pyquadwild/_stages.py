"""_stages.py — the three C++ stages, in a process of their own.

    python _stages.py '<job as JSON>'

``QuadWild`` starts it once per mesh: a segfault, an ``exit()`` or an uncaught
C++ exception ends this process and not the caller's, and what the libraries
print is captured without redirecting the caller's own stdout.

It only needs the standard library, so that starting it stays cheap.
"""

from __future__ import annotations

import faulthandler
import json
import math
import platform
import sys
import time
from ctypes import (
    POINTER, Structure, addressof, byref, c_bool, c_char_p, c_double, c_float, c_int,
    c_void_p, cdll, sizeof,
)
from pathlib import Path

LIB_NAMES = {
    "Windows": ("lib_quadwild.dll",      "lib_quadpatches.dll"),
    "Darwin":  ("liblib_quadwild.dylib", "liblib_quadpatches.dylib"),
}.get(platform.system(), ("liblib_quadwild.so", "liblib_quadpatches.so"))


class _Parameters(Structure):
    """Parameters for ``remeshAndField2`` (stage 1)."""

    _fields_ = [
        ("remesh",      c_bool),    # run built-in decimation / repair
        ("sharpAngle",  c_float),   # sharp angle threshold in degrees; -1 ⇒ disabled
        ("alpha",       c_float),   # unused by the lib – kept for ABI compat
        ("scaleFact",   c_float),   # unused by the lib – kept for ABI compat
        ("hasFeature",  c_bool),    # whether a .sharp file exists
        ("hasField",    c_bool),    # whether a pre-computed .rosy field exists
    ]


class _FloatVector(Structure):
    """Read-only ``std::vector<float>``: three pointers in libstdc++, libc++ and MSVC release."""

    _fields_ = [("begin", c_void_p), ("end", c_void_p), ("capacity", c_void_p)]

    @classmethod
    def view(cls, array):
        """Point at a ctypes float array, which the caller must keep alive."""
        begin = addressof(array)
        end = begin + sizeof(array)
        return cls(begin, end, end)


class _QRParameters(Structure):
    """Parameters for ``quadPatches`` (stage 3 — ILP quadrangulation)."""

    _fields_ = [
        ("useFlowSolver",                            c_bool),
        ("flow_config_filename",                     c_char_p),
        ("satsuma_config_filename",                  c_char_p),
        ("initialRemeshing",                         c_bool),
        ("initialRemeshingEdgeFactor",               c_double),
        ("reproject",                                c_bool),
        ("splitConcaves",                            c_bool),
        ("finalSmoothing",                           c_bool),
        ("ilpMethod",                                c_int),
        ("alpha",                                    c_double),
        ("isometry",                                 c_bool),
        ("regularityQuadrilaterals",                 c_bool),
        ("regularityNonQuadrilaterals",              c_bool),
        ("regularityNonQuadrilateralsWeight",        c_double),
        ("alignSingularities",                       c_bool),
        ("alignSingularitiesWeight",                 c_double),
        ("repeatLosingConstraintsIterations",        c_bool),
        ("repeatLosingConstraintsQuads",             c_bool),
        ("repeatLosingConstraintsNonQuads",          c_bool),
        ("repeatLosingConstraintsAlign",             c_bool),
        ("feasibilityFix",                           c_bool),
        ("hardParityConstraint",                     c_bool),
        ("timeLimit",                                c_double),
        ("gapLimit",                                 c_double),
        ("minimumGap",                               c_double),
        ("callbackTimeLimit",                        _FloatVector),
        ("callbackGapLimit",                         _FloatVector),
        ("chartSmoothingIterations",                 c_int),
        ("quadrangulationFixedSmoothingIterations",  c_int),
        ("quadrangulationNonFixedSmoothingIterations", c_int),
        ("doubletRemoval",                           c_bool),
        ("resultSmoothingIterations",                c_int),
        ("resultSmoothingNRing",                     c_double),
        ("resultSmoothingLaplacianIterations",       c_int),
        ("resultSmoothingLaplacianNRing",            c_double),
    ]


def load_libraries(libs_dir: Path) -> tuple:
    """Load the two shared libraries of this platform; raise ``OSError`` if one is missing."""
    qw, qp = (cdll.LoadLibrary(str(libs_dir / name)) for name in LIB_NAMES)

    qw.remeshAndField2.argtypes = [POINTER(_Parameters), c_char_p, c_char_p, c_char_p]
    qw.remeshAndField2.restype  = None
    qw.trace2.argtypes          = [c_char_p]
    qw.trace2.restype           = c_bool
    qp.quadPatches.argtypes     = [c_char_p, POINTER(_QRParameters), c_float, c_int, c_bool]
    qp.quadPatches.restype      = c_int
    return qw, qp


def scale_factor_for(n_faces: int, target_quads: int) -> float:
    """The scale factor that should give *target_quads* quads on a mesh of *n_faces* triangles."""
    return max(0.01, min(10.0, math.sqrt(n_faces / (2.0 * target_quads))))


def solver_parameters(solver: dict) -> tuple[_QRParameters, list]:
    """Fill the C++ struct from its field names; the list keeps alive what it points at."""
    params, alive = _QRParameters(), []
    for name, value in solver.items():
        if isinstance(value, str):
            value = value.encode()
        elif isinstance(value, list):
            alive.append((c_float * len(value))(*value))
            value = _FloatVector.view(alive[-1])
        setattr(params, name, value)
    return params, alive


def run(job: dict) -> None:
    if job["timeout"]:
        faulthandler.dump_traceback_later(job["timeout"], exit=True)  # also stops the C++ code

    qw, qp = load_libraries(Path(job["libs_dir"]))
    base = job["base"]
    remeshed = base + "_rem"

    start = time.perf_counter()

    def stage_done(number: int) -> None:
        print(f"stage {number} done at {time.perf_counter() - start:.2f} s", flush=True)

    stage1 = _Parameters(alpha=0.01, scaleFact=1.0, hasField=False, **job["stage1"])
    qw.remeshAndField2(
        byref(stage1), f"{base}.obj".encode(), f"{remeshed}.sharp".encode(), f"{remeshed}.rosy".encode(),
    )
    stage_done(1)

    scale_factor = job["scale_factor"]
    if (job["target_quad_count"] or 0) > 0:
        with open(remeshed + ".obj", encoding="utf-8") as obj:
            n_faces = sum(line.startswith("f ") for line in obj)
        scale_factor = scale_factor_for(n_faces, job["target_quad_count"])
        print(f"remeshed faces={n_faces}, scale factor={scale_factor:.4f}", flush=True)

    if not qw.trace2(remeshed.encode()):
        sys.exit("trace2 failed: the mesh may have degenerate geometry or too few faces")
    stage_done(2)

    solver, _alive = solver_parameters(job["solver"])
    code = qp.quadPatches(
        f"{remeshed}_p0.obj".encode(), byref(solver), scale_factor, job["fixed_chart_clusters"], job["enable_smoothing"],
    )
    if code != 0:
        sys.exit(f"quadPatches returned {code}")
    stage_done(3)


if __name__ == "__main__":
    run(json.loads(sys.argv[1]))
