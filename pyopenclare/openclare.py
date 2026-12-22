"""openclare.py — Python wrapper for the openclare C library, a quad remesher.

The library (https://github.com/marcgardent/openclare, v0.46.1, GPL-3.0) is shipped in
``libs/``.  It runs in a child process (see ``_worker.py``): a crash raises
:class:`OpenClareError` instead of taking the caller down.
"""

from __future__ import annotations

import logging
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional, Union

import numpy as np
import trimesh

log = logging.getLogger(__name__)

__all__ = ["OpenClare", "OpenClareError"]

_WORKER = Path(__file__).with_name("_worker.py")
_LIB_NAME = {
    "Windows": "openclare_capi.dll",
    "Darwin":  "libopenclare_capi.dylib",
}.get(platform.system(), "libopenclare_capi.so")
_PRESETS = ("hard-surface", "organic", "animation")


class OpenClareError(RuntimeError):
    """Raised when openclare is not available, refuses its input, crashes or takes too long."""


class OpenClare:
    """Quad remesher running the openclare C library found at *lib_path*.

    *lib_path* defaults to the library of this platform in the ``libs/`` folder
    alongside this file.  Raises :class:`OpenClareError` if the file does not exist.
    """

    def __init__(self, lib_path: Optional[Union[str, Path]] = None) -> None:
        self._lib_path = Path(lib_path).resolve() if lib_path else Path(__file__).with_name("libs") / _LIB_NAME
        if not self._lib_path.is_file():
            raise OpenClareError(f"openclare library not found: {self._lib_path}")

    def remesh(
        self,
        mesh: trimesh.Trimesh,
        *,
        target_quad_count: Optional[int] = None,
        preset: str = "hard-surface",
        timeout: Optional[float] = None,
        **settings,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Remesh one triangle mesh; return ``(vertices, faces)``.

        Faces are rows of the same length: a shorter face repeats its last index,
        as in the "arrays" output of ``QuadWild.remesh``.

        Parameters
        ----------
        target_quad_count:
            How many quads to make.  Ignored when *largest_quad* is given; the
            preset decides when neither is.
        preset:
            ``"hard-surface"``, ``"organic"`` or ``"animation"``.
        timeout:
            Seconds after which openclare is stopped.  No limit by default.
        settings:
            openclare's own settings, on top of the preset: ``adaptivity``,
            ``edge_angle``, ``quads_around``...  ``largest_quad`` and
            ``smallest_quad`` are edge lengths in the units of the mesh.

        Raises
        ------
        OpenClareError
            If a setting is wrong, or if openclare fails or exceeds *timeout*.
        """
        if preset not in _PRESETS:
            raise OpenClareError(f"Unknown openclare preset: {preset} (choose from {', '.join(_PRESETS)})")
        if "largest_quad" in settings:  # openclare reads it before smallest_quad
            settings = {"largest_quad": settings.pop("largest_quad"), **settings}
        elif "smallest_quad" in settings:
            raise OpenClareError("smallest_quad needs a largest_quad")
        elif target_quad_count is not None:
            settings = {"quads": target_quad_count, **settings}
        # Lower case: openclare writes true, false and none.
        settings_text = "".join(f"{key} = {str(value).lower()}\n" for key, value in settings.items())

        with tempfile.TemporaryDirectory(prefix="openclare_") as tmp:
            input_path, output_path = Path(tmp) / "input.npz", Path(tmp) / "output.npz"
            np.savez(input_path, vertices=mesh.vertices, faces=mesh.faces)
            self._run_worker([str(input_path), str(output_path), str(self._lib_path), preset, settings_text], timeout)
            if not output_path.is_file():
                raise OpenClareError("openclare ended without writing a mesh")
            with np.load(output_path) as out:
                vertices, sizes, corners = out["vertices"], out["sizes"], out["corners"]
                log.info("[openclare] %s", str(out["report"]).replace("\n", " | "))
        if len(sizes) == 0:
            raise OpenClareError("openclare made no quad: ask for more of them, or for smaller ones")
        return vertices.astype(np.float64), _pad_faces(sizes.astype(np.int64), corners.astype(np.int64))

    @staticmethod
    def _run_worker(arguments: list[str], timeout: Optional[float]) -> None:
        """Run ``_worker.py``; raise :class:`OpenClareError` with its last lines if it fails."""
        try:
            run = subprocess.run(
                [sys.executable, "-I", str(_WORKER), *arguments],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise OpenClareError(f"openclare did not finish within {timeout} s. {_last_lines(exc.stdout)}") from exc
        if run.returncode != 0:
            raise OpenClareError(f"openclare stopped with code {run.returncode}. {_last_lines(run.stdout)}")


def _last_lines(output: Optional[bytes]) -> str:
    lines = (output or b"").decode(errors="replace").strip().splitlines()
    return " | ".join(lines[-5:]) or "It printed nothing"


def _pad_faces(sizes: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """One row per face from its *sizes* and the *corners* of all of them; the last corner fills the row."""
    first = np.cumsum(sizes) - sizes
    column = np.arange(sizes.max())
    return corners[first[:, None] + np.minimum(column, sizes[:, None] - 1)]
