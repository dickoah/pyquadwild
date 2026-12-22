"""Run openclare on one triangle mesh, in a process of its own.

    python openclare_worker.py input.npz output.npz [preset] [settings]

``input.npz`` holds ``vertices`` (n, 3) and ``faces`` (m, 3). ``output.npz``
receives ``vertices``, ``sizes`` (corners per face), ``corners`` (vertex of each
corner, face after face) and ``report`` (openclare's "key = value" lines).
``settings`` adjusts the preset, in the same form: "quads = 3000".

The library is GPL-3.0 and is not shipped here: ``OPENCLARE_LIB`` gives its path,
by default the release unpacked beside this repository.
"""

from __future__ import annotations

import ctypes
import os
import resource
import sys
from pathlib import Path

import numpy as np

LIB_PATH = Path(os.environ.get(
    "OPENCLARE_LIB",
    Path(__file__).resolve().parent.parent
    / "openclare-capi-0.46.1-linux-x64/lib/libopenclare_capi.so",
))
MEMORY_LIMIT_BYTES = 24 * 1024**3


def load_library() -> ctypes.CDLL:
    pointer, size, text = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.openclare_remesh.restype = pointer
    lib.openclare_remesh.argtypes = [
        pointer, size,                    # positions
        pointer, size,                    # triangles
        pointer, size,                    # corner_vertices
        pointer, pointer,                 # density, triangle_groups
        pointer, size,                    # edges
        pointer, pointer, pointer, size,  # guide curves
        pointer, pointer, size,           # poles
        text, text,                       # preset, settings
        pointer, pointer,                 # on_stage, user
    ]
    lib.openclare_result_ok.restype = ctypes.c_int32
    lib.openclare_result_error.restype = lib.openclare_result_report.restype = text
    for name in ("vertex", "face", "corner"):
        getattr(lib, f"openclare_result_{name}_count").restype = size
    for name in ("ok", "error", "report", "vertex_count", "face_count", "corner_count", "free"):
        getattr(lib, f"openclare_result_{name}").argtypes = [pointer]
    lib.openclare_result_copy_positions.argtypes = [pointer, pointer]
    lib.openclare_result_copy_faces.argtypes = [pointer, pointer, pointer]
    lib.openclare_result_copy_positions.restype = lib.openclare_result_copy_faces.restype = None
    lib.openclare_result_free.restype = None
    return lib


def remesh(vertices: np.ndarray, faces: np.ndarray, preset: str, settings: str) -> dict:
    lib = load_library()
    positions = np.ascontiguousarray(vertices, dtype=np.float32)
    triangles = np.ascontiguousarray(faces, dtype=np.uint32)
    result = lib.openclare_remesh(
        positions.ctypes.data, len(positions), triangles.ctypes.data, len(triangles),
        None, 0, None, None, None, 0, None, None, None, 0, None, None, 0,
        preset.encode(), settings.encode(), None, None,
    )
    try:
        if not lib.openclare_result_ok(result):
            raise RuntimeError(lib.openclare_result_error(result).decode())
        out_vertices = np.empty((lib.openclare_result_vertex_count(result), 3), dtype=np.float32)
        sizes = np.empty(lib.openclare_result_face_count(result), dtype=np.uint32)
        corners = np.empty(lib.openclare_result_corner_count(result), dtype=np.uint32)
        lib.openclare_result_copy_positions(result, out_vertices.ctypes.data)
        lib.openclare_result_copy_faces(result, sizes.ctypes.data, corners.ctypes.data)
        report = lib.openclare_result_report(result).decode()
    finally:
        lib.openclare_result_free(result)
    return {"vertices": out_vertices, "sizes": sizes, "corners": corners, "report": np.array(report)}


def main() -> None:
    input_path, output_path = sys.argv[1:3]
    preset = sys.argv[3] if len(sys.argv) > 3 else ""
    settings = sys.argv[4] if len(sys.argv) > 4 else ""
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))
    with np.load(input_path) as data:
        vertices, faces = data["vertices"], data["faces"]
    try:
        result = remesh(vertices, faces, preset, settings)
    except (OSError, RuntimeError) as exc:
        sys.exit(f"openclare: {exc}")
    np.savez(output_path, **result)


if __name__ == "__main__":
    main()
