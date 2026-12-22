"""Tests of quadretopo and its engines, on meshes built here.

    pytest tests/test_quadretopo.py
"""

import numpy as np
import pytest
import trimesh

import quadretopo
from pyopenclare import OpenClare, OpenClareError
from pyopenclare.openclare import _pad_faces


@pytest.fixture
def scene() -> trimesh.Scene:
    """A box, and a cylinder moved away from it by its node."""
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box().subdivide().subdivide(), node_name="box")
    scene.add_geometry(
        trimesh.creation.cylinder(radius=0.5, height=2),
        node_name="cylinder", geom_name="cylinder", transform=trimesh.transformations.translation_matrix([5, 0, 0]),
    )
    return scene


@pytest.fixture
def flat_point() -> trimesh.Trimesh:
    """One triangle with no extent, which no engine can remesh."""
    return trimesh.Trimesh(np.zeros((3, 3)), [[0, 1, 2]], process=False)


def test_target_is_shared_by_triangle_count(scene):
    triangles = {"box": 192, "cylinder": len(scene.geometry["cylinder"].faces)}
    total = sum(triangles.values())

    def targets(target_quads):
        return {name: target for name, _, target in quadretopo.scene_parts(scene, target_quads=target_quads)}

    assert targets(1000) == {name: round(1000 * count / total) for name, count in triangles.items()}
    assert targets(None) == triangles
    assert targets(0) == {"box": 0, "cylinder": 0}
    assert targets(10) == {"box": 50, "cylinder": 50}


def test_merge_gives_one_part(scene):
    result = quadretopo.remesh(scene, target_quads=500, merge=True)

    assert list(result.parts) == ["mesh"]
    assert result.targets == {"mesh": 500}
    assert np.allclose(result.parts["mesh"].to_trimesh().bounds, scene.bounds, atol=0.02)


def test_shorter_faces_end_with_minus_one():
    assert _pad_faces(np.array([4, 3]), np.arange(7)).tolist() == [[0, 1, 2, 3], [4, 5, 6, 6]]
    faces = quadretopo._mark_padding(np.array([[0, 1, 2, 3], [0, 1, 2, 2]]))
    assert faces.tolist() == [[0, 1, 2, 3], [0, 1, 2, -1]]

    square = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    assert quadretopo.QuadMesh(square, faces).to_trimesh().faces.tolist() == [[0, 1, 2], [0, 2, 3], [0, 1, 2]]


def test_parts_are_remeshed_in_world_space_and_a_failed_one_is_reported(scene, flat_point):
    scene.add_geometry(flat_point, node_name="flat")
    result = quadretopo.remesh(scene, target_quads=1000, workers=3)

    assert list(result.targets) == ["box", "cylinder", "flat"]
    assert list(result.parts) == ["box", "cylinder"]
    for mesh in result.parts.values():
        assert mesh.vertices.dtype == np.float64 and mesh.faces.dtype == np.int64
        assert mesh.faces.shape[1] == 4 and (mesh.faces >= 0).all()
    assert np.allclose(result.parts["cylinder"].to_trimesh().bounds, [[4.5, -0.5, -1], [5.5, 0.5, 1]], atol=0.02)
    assert list(result.failed) == ["flat"]
    assert "no extent" in result.failed["flat"]


def test_nothing_to_return_raises(flat_point):
    with pytest.raises(quadretopo.RemeshError, match="Unknown engine: blender"):
        quadretopo.remesh(trimesh.creation.box(), engine="blender")
    with pytest.raises(quadretopo.RemeshError, match="No triangle geometry"):
        quadretopo.remesh(trimesh.Scene())
    with pytest.raises(quadretopo.RemeshError, match="failed on every part. mesh: .*no extent"):
        quadretopo.remesh(flat_point)


def test_openclare_respects_its_target(scene):
    result = quadretopo.remesh(scene, engine="openclare", target_quads=2000)

    assert result.failed == {}
    for name, mesh in result.parts.items():
        assert mesh.vertices.dtype == np.float64 and mesh.faces.dtype == np.int64
        assert len(mesh.faces) == pytest.approx(result.targets[name], rel=0.1)


def test_openclare_errors():
    box = trimesh.creation.box()
    with pytest.raises(OpenClareError, match="Unknown openclare preset"):
        OpenClare().remesh(box, preset="soft")
    with pytest.raises(OpenClareError, match="needs a largest_quad"):
        OpenClare().remesh(box, smallest_quad=0.1)
    with pytest.raises(OpenClareError, match="unknown setting 'colour'"):
        OpenClare().remesh(box, colour=1)
    with pytest.raises(OpenClareError, match="did not finish within 0.01 s"):
        OpenClare().remesh(box, timeout=0.01)


def test_openclare_without_a_library(monkeypatch, tmp_path):
    with pytest.raises(OpenClareError, match="missing.so"):
        OpenClare(tmp_path / "missing.so")
    monkeypatch.setattr("pyopenclare.openclare._LIB_NAME", "missing.so")
    assert "missing.so" in quadretopo.engines()["openclare"]
    with pytest.raises(quadretopo.RemeshError, match="missing.so"):
        quadretopo.remesh(trimesh.creation.box(), engine="openclare")
