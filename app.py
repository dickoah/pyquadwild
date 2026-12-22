"""app.py — Flask backend for the QuadWild HTML UI.

Run with:
    python app.py
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import base64

import numpy as np
from flask import Flask, jsonify, request, send_file, send_from_directory

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s:%(name)s:%(message)s",
)

import trimesh

from pyquadwild import QuadWild, QuadWildError

app = Flask(__name__, static_folder="static")

_qw = QuadWild()

# The other engines live beside this repository, each run in a subprocess.
WORKSPACE = Path(__file__).resolve().parent.parent
OPENCLARE_WORKER = Path(__file__).with_name("openclare_worker.py")
OPENCLARE_PRESETS = ("hard-surface", "organic", "animation")
OPENCLARE_SETTINGS = (
    "adaptivity", "quads_a_turn", "quads_around", "edge_angle", "alignment", "singularity_reach", "volume_fit",
)
AUTOREMESHER_BIN = WORKSPACE / "autoremesher-1.2.0/squashfs-root/usr/bin/autoremesher"
SQUADGEN_DIR = WORKSPACE / "SQuadGen"
SQUADGEN_CACHE = Path.home() / ".cache/quadwild-app/squadgen"
SQUADGEN_CACHED_PARTS = 40  # about 100 MB each
# The advanced setting of each engine that replaces the quad target.
DENSITY_SETTINGS = {"openclare": "openclare_size_max", "squadgen": "squadgen_subdivisions"}
PART_TIMEOUT_S = 600
QUADWILD_WORKERS = (os.cpu_count() or 2) // 2  # parts remeshed at once, one core each
MIN_QUADS_PER_PART = 50

Quads = tuple[np.ndarray, list[list[int]]]  # vertices, faces of any size


def scene_parts(scene: trimesh.Scene, merge: bool, target_quads: int | None) -> list[tuple[str, trimesh.Trimesh, int]]:
    """Split *scene* into (name, mesh in world space, quad target), the same for every engine.

    The target is shared between the parts by face count; None asks for as many
    quads as each part has triangles, and 0 leaves the density to the engine.
    """
    parts = []
    for node in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node]
        geom = scene.geometry[geom_name]
        if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
            parts.append((node, geom.copy().apply_transform(transform)))
    if not parts:
        raise ValueError("No triangle geometry in this file")
    if merge:
        parts = [("mesh", trimesh.util.concatenate([mesh for _, mesh in parts]))]
    total = sum(len(mesh.faces) for _, mesh in parts)
    if target_quads is None:
        target_quads = total
    return [
        (name, mesh, max(MIN_QUADS_PER_PART, round(target_quads * len(mesh.faces) / total)) if target_quads > 0 else 0)
        for name, mesh in parts
    ]


def run_engine(command: list[str], timeout: int = PART_TIMEOUT_S, **kwargs) -> str:
    """Run an engine in a subprocess, so that a crash cannot take the app down; return its output."""
    run = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
        timeout=timeout, **kwargs,
    )
    if run.returncode != 0:
        tail = "\n".join(run.stdout.strip().splitlines()[-5:])
        raise RuntimeError(f"stopped with code {run.returncode}: {tail}")
    return run.stdout


def openclare_settings(s: dict, parts: list[tuple[str, trimesh.Trimesh, int]]) -> str:
    """The "key = value" lines of what the user filled in; the preset decides the rest."""
    given = {key: float(s[f"openclare_{key}"]) for key in OPENCLARE_SETTINGS if s.get(f"openclare_{key}") is not None}
    largest, smallest = s.get("openclare_size_max"), s.get("openclare_size_min")
    if smallest is not None and largest is None:
        raise ValueError("Quad Size Min needs a Quad Size Max")
    if largest is not None:
        bounds = np.vstack([mesh.bounds for _, mesh, _ in parts])
        percent = float(np.linalg.norm(np.ptp(bounds, axis=0))) / 100
        given["largest_quad"] = float(largest) * percent  # openclare reads it before the smallest
        if smallest is not None:
            given["smallest_quad"] = float(smallest) * percent
    return "".join(f"{key} = {value}\n" for key, value in given.items())


def remesh_openclare(mesh: trimesh.Trimesh, target_quads: int, preset: str, settings: str) -> Quads:
    if target_quads > 0:
        settings += f"quads = {target_quads}\n"
    if preset not in OPENCLARE_PRESETS:
        raise ValueError(f"Unknown openclare preset: {preset}")
    with tempfile.TemporaryDirectory(prefix="openclare_") as tmp:
        input_path, output_path = Path(tmp) / "input.npz", Path(tmp) / "output.npz"
        np.savez(input_path, vertices=mesh.vertices, faces=mesh.faces)
        run_engine([sys.executable, str(OPENCLARE_WORKER), str(input_path), str(output_path), preset, settings])
        with np.load(output_path) as out:
            vertices, sizes, corners = out["vertices"], out["sizes"], out["corners"]
            logging.info("[openclare] %s", str(out["report"]).replace("\n", " | "))
    return vertices, [face.tolist() for face in np.split(corners, np.cumsum(sizes)[:-1])]


def remesh_autoremesher(mesh: trimesh.Trimesh, target_quads: int, sharp_edge: float) -> Quads:
    with tempfile.TemporaryDirectory(prefix="autoremesher_") as tmp:
        input_path, output_path = Path(tmp) / "input.obj", Path(tmp) / "output.obj"
        # It reads split vertices (UV seams, hard normals) as borders: weld them first.
        welded = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
        welded.merge_vertices()
        welded.export(input_path)
        command = [str(AUTOREMESHER_BIN), "--input", str(input_path), "--output", str(output_path), "--sharp-edge", str(sharp_edge)]
        if target_quads > 0:
            command += ["--target-quads", str(target_quads)]
        run_engine(command, env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
        if not output_path.is_file():
            raise RuntimeError("AutoRemesher wrote no mesh")
        return read_obj(output_path)


def generate_squadgen(files: list[Path]) -> str:
    """Run the model on *files* in one process (loading it is slow), into the cache; return its log."""
    file_list = files[0].with_name("files.json")
    file_list.write_text(json.dumps([str(file) for file in files]))
    config, weights = SQUADGEN_DIR / "squadgen/network/config", SQUADGEN_DIR / "checkpoints/ckpts"
    return run_engine(
        [
            str(SQUADGEN_DIR / ".venv/bin/python"), "infer_sqdiffuse.py",
            "--input_filelist", str(file_list),
            "--results_dir", str(SQUADGEN_CACHE.parent), "--name", SQUADGEN_CACHE.name,
            "--ae_config", str(config / "sqvae_geomae.yaml"), "--ae_pth", str(weights / "sqvae_geomae.safetensors"),
            "--model_config", str(config / "sqdiffuse.yaml"), "--model_pth", str(weights / "sqdiffuse.safetensors"),
            "--res", "8192", "--n_gen", "1", "--is_skip", "0", "--use_latent_smoothing", "1",
        ],
        timeout=PART_TIMEOUT_S * len(files), cwd=SQUADGEN_DIR,
    )


def extract_squadgen(generated: Path, output: Path, target_quads: int, s: dict) -> Quads:
    """Extract the quads of a layout the model made; each subdivision makes four quads of one."""
    def extract(subdivisions: int) -> Quads:
        output.unlink(missing_ok=True)
        log = run_engine([
            str(SQUADGEN_DIR / "QuadTools/build/QuadExtraction"),
            "-i", str(generated / "gt_mesh_subdiv.ply"), "-f", str(generated / "gen_000/extract_mesh.npz"),
            "-o", str(output), "-a", "150", "-s", str(subdivisions),
            f"--div={int(s.get('squadgen_finer_layout', False))}",
            "-r", str(int(s.get("squadgen_smoothing", 15))),
            "-t", str(float(s.get("squadgen_threshold", 0.1))),
            f"--ringsize={int(s.get('squadgen_ring_size', 8))}",
        ])
        if not output.is_file():
            raise RuntimeError("no quad mesh extracted: " + " / ".join(log.strip().splitlines()[-2:]))
        return read_ply(output)

    subdivisions = s.get("squadgen_subdivisions")
    if subdivisions is None:
        layout_quads = len(extract(0)[1])
        subdivisions = max(0, round(math.log(target_quads / layout_quads, 4)))
    return extract(int(subdivisions))


def remesh_squadgen(parts: list[tuple[str, trimesh.Trimesh, int]], s: dict) -> tuple[dict[str, Quads], list[str]]:
    """Generate a layout for each part not in the cache, then extract its quads at the density asked for."""
    results, failed, log = {}, [], ""
    with tempfile.TemporaryDirectory(prefix="squadgen_") as tmp:
        files = []
        for _, mesh, _ in parts:
            welded = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
            welded.merge_vertices()
            ply = welded.export(file_type="ply")
            files.append(Path(tmp) / f"{hashlib.sha256(ply).hexdigest()[:16]}.ply")
            files[-1].write_bytes(ply)
        missing = [file for file in dict.fromkeys(files) if not (SQUADGEN_CACHE / file.stem / "gen_000/extract_mesh.npz").is_file()]
        logging.info("[squadgen] %d parts, %d to generate", len(parts), len(missing))
        if missing:
            log = generate_squadgen(missing)
        for file, (name, _, target) in zip(files, parts):
            generated = SQUADGEN_CACHE / file.stem
            if not (generated / "gen_000/extract_mesh.npz").is_file():
                errors = [line for line in log.splitlines() if line.startswith("Error:") and file.name in line]
                failed.append(f"{name}: {errors[0] if errors else 'no layout generated'}")
                continue
            generated.touch()
            try:
                results[name] = extract_squadgen(generated, Path(tmp) / "quads.ply", target, s)
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                failed.append(f"{name}: {exc}")
    for old in sorted(SQUADGEN_CACHE.iterdir(), key=lambda d: d.stat().st_mtime)[:-SQUADGEN_CACHED_PARTS]:
        shutil.rmtree(old)
    return results, failed


def read_obj(path: Path) -> Quads:
    """Read vertices and faces as they are: trimesh would triangulate the quads."""
    vertices, faces = [], []
    for line in path.read_text().splitlines():
        kind, *values = line.split() or [""]
        if kind == "v":
            vertices.append([float(x) for x in values[:3]])
        elif kind == "f":
            faces.append([int(corner.split("/")[0]) - 1 for corner in values])
    return np.array(vertices), faces


def read_ply(path: Path) -> Quads:
    import pymeshlab

    meshes = pymeshlab.MeshSet()
    meshes.load_new_mesh(str(path))
    mesh = meshes.current_mesh()
    return mesh.vertex_matrix(), [[int(i) for i in face] for face in mesh.polygonal_face_list()]


def remesh_quadwild(mesh: trimesh.Trimesh, target_quads: int, options: dict) -> Quads:
    """Remesh with QuadWild, through its "arrays" output: the only one that keeps the quads."""
    vertices, faces = _qw.remesh(mesh, target_quad_count=target_quads or None, output_format="arrays", **options)
    # Triangles come padded to four corners by repeating the last one.
    return vertices, [list(dict.fromkeys(face)) for face in faces.tolist()]


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/convert_to_glb", methods=["POST"])
def convert_to_glb():
    """Accept any mesh format, load with trimesh, and return GLB bytes."""
    f = request.files.get("file")
    if f is None:
        return "No file uploaded", 400

    suffix = Path(f.filename).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        f.save(tmp)
        tmp_path = tmp.name

    try:
        scene = trimesh.load(tmp_path, force="scene")
        buf = io.BytesIO()
        scene.export(buf, file_type="glb")
        buf.seek(0)
        return send_file(buf, mimetype="model/gltf-binary", download_name="preview.glb")
    except Exception as exc:
        return f"Conversion error: {exc}", 500
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.route("/remesh_quads", methods=["POST"])
def remesh_quads():
    """Run the QuadWild pipeline and return the result as GLB."""
    f = request.files.get("file")
    if f is None:
        return "No file uploaded", 400

    raw_settings = request.form.get("settings", "{}")
    try:
        s = json.loads(raw_settings)
    except json.JSONDecodeError:
        return "Invalid settings JSON", 400

    suffix = Path(f.filename).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        f.save(tmp)
        tmp_path = tmp.name

    try:
        scene = trimesh.load(tmp_path, force="scene")
        engine = s.get("engine", "quadwild")
        target_quads = int(s.get("target_quad_count", 0))
        if engine in DENSITY_SETTINGS:
            if s.get(DENSITY_SETTINGS[engine]) is not None:
                target_quads = 0
            elif target_quads == 0:
                target_quads = None
        parts = scene_parts(scene, s.get("merge_geometries", False), target_quads)

        if engine == "squadgen":
            remesh_part = None  # takes all the parts at once
        elif engine == "autoremesher":
            def remesh_part(mesh, target):
                return remesh_autoremesher(mesh, target, float(s.get("autoremesher_sharp_edge", 90)))
        elif engine == "openclare":
            settings = openclare_settings(s, parts)

            def remesh_part(mesh, target):
                return remesh_openclare(mesh, target, s.get("openclare_preset", "hard-surface"), settings)
        elif engine == "quadwild":
            options = dict(
                enable_preprocess=s.get("enable_preprocess", True),
                enable_sharp=s.get("enable_sharp", True),
                sharp_angle=float(s.get("sharp_angle", 45)),
                enable_smoothing=s.get("enable_smoothing", True),
                scale_factor=float(s.get("scale_factor", 1.0)),
                alpha=float(s.get("alpha", 0.005)),
                ilp_method=s.get("ilp_method", "LEASTSQUARES"),
                time_limit=int(s.get("time_limit", 200)),
                gap_limit=float(s.get("gap_limit", 0.0)),
                minimum_gap=float(s.get("minimum_gap", 0.4)),
                isometry=s.get("isometry", True),
                regularity_quads=s.get("regularity_quads", True),
                regularity_non_quads=s.get("regularity_non_quads", True),
                regularity_non_quads_weight=float(s.get("regularity_non_quads_weight", 0.9)),
                align_singularities=s.get("align_singularities", True),
                align_singularities_weight=float(s.get("align_singularities_weight", 0.1)),
                repeat_losing_iterations=s.get("repeat_losing_iterations", True),
                repeat_losing_quads=s.get("repeat_losing_quads", False),
                repeat_losing_non_quads=s.get("repeat_losing_non_quads", False),
                repeat_losing_align=s.get("repeat_losing_align", True),
                hard_parity_constraint=s.get("hard_parity_constraint", True),
                fixed_chart_clusters=int(s.get("fixed_chart_clusters", 0)),
                flow_config=s.get("flow_config", "SIMPLE"),
                satsuma_config=s.get("satsuma_config", "LEMON"),
            )

            def remesh_part(mesh, target):
                return remesh_quadwild(mesh, target, options)
        else:
            return f"Unknown engine: {engine}", 400

        # --- Remesh part by part: one that fails is reported, the others are kept ---
        start = time.perf_counter()
        results, failed = remesh_squadgen(parts, s) if engine == "squadgen" else ({}, [])

        def remesh_or_error(part: tuple[str, trimesh.Trimesh, int]) -> Quads | str:
            name, mesh, target = part
            try:
                return remesh_part(mesh, target)
            except (QuadWildError, RuntimeError, subprocess.TimeoutExpired) as exc:
                logging.warning("[%s] part %s failed: %s", engine, name, exc)
                return f"{name}: {exc}"

        with ThreadPoolExecutor(QUADWILD_WORKERS if engine == "quadwild" else 1) as pool:
            for (name, _, _), result in zip(parts, pool.map(remesh_or_error, parts if remesh_part else [])):
                if isinstance(result, str):
                    failed.append(result)
                else:
                    results[name] = result
        seconds = time.perf_counter() - start
        if not results:
            return f"{engine} failed on every part. {failed[0]}", 500

        # --- Build quad OBJ (preserves quad topology, all geometries) ---
        obj_lines = [f"# {engine} quad-remesh result"]
        vert_offset = 0
        for name, (vertices, faces) in results.items():
            obj_lines.append(f"o {name}")
            obj_lines.extend(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in vertices)
            obj_lines.extend("f " + " ".join(str(i + 1 + vert_offset) for i in face) for face in faces)
            vert_offset += len(vertices)
        obj_text = "\n".join(obj_lines) + "\n"

        # --- Triangulate each geometry separately; export as multi-part GLB ---
        glb_scene = trimesh.Scene()
        for name, (vertices, faces) in results.items():
            tri_faces = [[face[0], face[i], face[i + 1]] for face in faces for i in range(1, len(face) - 1)]
            tri_geom = trimesh.Trimesh(
                vertices=vertices,
                faces=np.array(tri_faces, dtype=np.int64) if tri_faces else np.empty((0, 3), dtype=np.int64),
                process=False,
            )
            glb_scene.add_geometry(tri_geom, geom_name=name)
        buf_glb = io.BytesIO()
        glb_scene.export(buf_glb, file_type="glb")

        glb_b64 = base64.b64encode(buf_glb.getvalue()).decode("ascii")
        obj_b64 = base64.b64encode(obj_text.encode("utf-8")).decode("ascii")
        all_faces = [face for _, faces in results.values() for face in faces]
        quads = sum(len(face) == 4 for face in all_faces)
        return jsonify({
            "glb": glb_b64, "obj": obj_b64, "engine": engine, "seconds": round(seconds, 1),
            "quads": quads, "others": len(all_faces) - quads, "parts": len(parts), "failed": failed,
            "target": sum(target for _, _, target in parts),
        })

    except Exception as exc:
        return f"Unexpected error: {exc}", 500
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.route("/remesh_triangles", methods=["POST"])
def remesh_triangles():
    """Apply high-quality triangle remeshing using PyMeshLab and return GLB + OBJ."""
    try:
        import pymeshlab
    except ImportError:
        return "pymeshlab is not installed", 503

    f = request.files.get("file")
    if f is None:
        return "No file uploaded", 400

    raw_settings = request.form.get("settings", "{}")
    try:
        s = json.loads(raw_settings)
    except json.JSONDecodeError:
        s = {}

    target_len = float(s.get("tri_target_len", 1.0))
    iterations = int(s.get("tri_iterations", 3))
    featuredeg = float(s.get("tri_feature_angle", 30.0))
    adaptive = bool(s.get("tri_adaptive", False))
    checksurfdist = bool(s.get("tri_check_surf_dist", True))
    maxsurfdist_pct = float(s.get("tri_max_surf_dist", 1.0))

    suffix = Path(f.filename).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        f.save(tmp)
        tmp_path = tmp.name

    try:
        # Load mesh as a Scene
        loaded = trimesh.load(tmp_path, force="scene", process=False)
        remeshed_geometries = {}
        
        for geom_name, geom in loaded.geometry.items():
            if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
                remeshed_geometries[geom_name] = geom
                continue

            # Export current geometry to a temporary OBJ for PyMeshLab
            with tempfile.NamedTemporaryFile(suffix=".obj", delete=False) as tmp_geom_in:
                geom_in_path = tmp_geom_in.name
            geom.export(geom_in_path)

            try:
                ms = pymeshlab.MeshSet()
                ms.load_new_mesh(geom_in_path)

                # Pre-cleanup: remove degenerate geometry
                ms.apply_filter("meshing_remove_duplicate_vertices")
                ms.apply_filter("meshing_remove_duplicate_faces")
                ms.apply_filter("meshing_repair_non_manifold_edges")
                ms.apply_filter("meshing_repair_non_manifold_vertices")

                # Apply isotropic explicit remeshing
                ms.apply_filter("meshing_isotropic_explicit_remeshing",
                    targetlen=pymeshlab.PercentageValue(target_len),
                    iterations=iterations,
                    adaptive=adaptive,
                    featuredeg=featuredeg,
                    checksurfdist=checksurfdist,
                    maxsurfdist=pymeshlab.PercentageValue(maxsurfdist_pct),
                )
                
                with tempfile.NamedTemporaryFile(suffix=".obj", delete=False) as tmp_geom_out:
                    geom_out_path = tmp_geom_out.name
                
                ms.save_current_mesh(geom_out_path)
                
                # Load the remeshed geometry back using trimesh
                remeshed_geom = trimesh.load(geom_out_path, process=False)
                if isinstance(remeshed_geom, trimesh.Scene):
                    remeshed_geom = remeshed_geom.dump(concatenate=True)
                
                remeshed_geometries[geom_name] = remeshed_geom
            finally:
                Path(geom_in_path).unlink(missing_ok=True)
                if 'geom_out_path' in locals():
                    Path(geom_out_path).unlink(missing_ok=True)
        
        # Reconstruct the scene preserving the original graph (transformations)
        out_scene = trimesh.Scene()
        for node_name in loaded.graph.nodes_geometry:
            transform, geom_name = loaded.graph[node_name]
            if geom_name in remeshed_geometries:
                out_scene.add_geometry(
                    remeshed_geometries[geom_name], 
                    geom_name=geom_name, 
                    node_name=node_name, 
                    transform=transform
                )
            
        # Build GLB preview
        buf_glb = io.BytesIO()
        out_scene.export(buf_glb, file_type="glb")

        # Build OBJ text natively from the scene
        obj_export = out_scene.export(file_type="obj")
        if isinstance(obj_export, bytes):
            obj_text = obj_export.decode("utf-8")
        else:
            obj_text = obj_export

        glb_b64 = base64.b64encode(buf_glb.getvalue()).decode("ascii")
        obj_b64 = base64.b64encode(obj_text.encode("utf-8")).decode("ascii")
        
        return jsonify({"glb": glb_b64, "obj": obj_b64})

    except Exception as exc:
        logging.exception("PyMeshLab remesh error")
        return f"PyMeshLab error: {exc}", 500
    finally:
        Path(tmp_path).unlink(missing_ok=True)


if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True)
