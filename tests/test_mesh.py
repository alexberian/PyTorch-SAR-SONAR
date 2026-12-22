import numpy as np
import pytest
import torch

from sarsonar import load_mesh, read_obj
from conftest import SPHERE


def test_fan_triangulation_and_negative_indices(tmp_path):
    path = tmp_path / 'quad.obj'
    path.write_text('v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n'
                    'f 1/1/1 2/2/1 3/3/1 4/4/1\n'
                    'f -4 -3 -1\n')
    verts, faces = read_obj(str(path))
    assert verts.shape == (4, 3) and verts.dtype == np.float32
    # a quad fans into (0,1,2), (0,2,3); negative indices count back from the last vertex
    np.testing.assert_array_equal(faces, [[0, 1, 2], [0, 2, 3], [0, 1, 3]])


def test_sphere_matches_pytorch3d_counts():
    # pytorch3d's load_obj gives 482 vertices and 960 triangles for this file
    verts, faces = read_obj(SPHERE)
    assert verts.shape == (482, 3)
    assert faces.shape == (960, 3)


def test_load_mesh_normalizes_and_levels():
    mesh = load_mesh(SPHERE, ground=False)
    lo, hi = mesh.verts.min(0).values, mesh.verts.max(0).values
    assert torch.isclose((hi - lo).norm(), torch.tensor(1.0), atol=1e-5)
    assert abs(float(lo[2])) < 1e-6
    torch.testing.assert_close((lo + hi)[:2] / 2, torch.zeros(2), atol=1e-5, rtol=0)
    torch.testing.assert_close(mesh.normals.norm(dim=1), torch.ones(mesh.num_faces))
    torch.testing.assert_close(mesh.materials[:, [0, 1, 4]].sum(1), torch.ones(mesh.num_faces))


def test_ground_plane():
    mesh = load_mesh(SPHERE, ground=True)
    bare = load_mesh(SPHERE, ground=False)
    assert mesh.num_faces == bare.num_faces + 2 * 100 * 100
    # every ground triangle faces up
    assert torch.all(mesh.normals[bare.num_faces:, 2] > 0.999)


def _sphere_with_mp(tmp_path, rows):
    obj = tmp_path / 'sphere.obj'
    obj.write_text(open(SPHERE).read())
    np.savetxt(tmp_path / 'sphere.mp', rows)
    return str(obj)


def test_per_triangle_materials(tmp_path):
    # a 5-column .mp is r a i d s, and gets the default alpha of 5
    _, faces = read_obj(SPHERE)
    raids = np.tile([0.5, 0.2, 0.7, 0.3, 0.3], (len(faces), 1))
    mesh = load_mesh(_sphere_with_mp(tmp_path, raids), ground=False)
    want = np.concatenate((raids, np.full((len(faces), 1), 5.0)), axis=1)
    torch.testing.assert_close(mesh.materials, torch.tensor(want, dtype=torch.float32))


def test_per_triangle_alpha(tmp_path):
    _, faces = read_obj(SPHERE)
    raidsa = np.tile([0.5, 0.2, 0.7, 0.3, 0.3, 5.0], (len(faces), 1))
    raidsa[::2, 5] = 20.0
    mesh = load_mesh(_sphere_with_mp(tmp_path, raidsa), ground=True, ground_raidsa=(1, 1, 1, 5, 0.1, 2.5))
    torch.testing.assert_close(mesh.materials[:len(faces)], torch.tensor(raidsa, dtype=torch.float32))
    assert torch.all(mesh.materials[len(faces):, 5] == 2.5)


def test_uniform_materials_take_five_or_six_values():
    five = load_mesh(SPHERE, ground=False, obj_raidsa=(1.0, 1.0, 100.0, 0.1, 0.9))
    six = load_mesh(SPHERE, ground=False, obj_raidsa=(1.0, 1.0, 100.0, 0.1, 0.9, 5.0))
    torch.testing.assert_close(five.materials, six.materials, rtol=0, atol=0)
    assert torch.all(load_mesh(SPHERE, ground=False, obj_raidsa=(1, 1, 1, 1, 1, 0.5)).materials[:, 5] == 0.5)


def test_bad_materials(tmp_path):
    _, faces = read_obj(SPHERE)
    with pytest.raises(ValueError, match='alpha'):
        load_mesh(SPHERE, ground=False, obj_raidsa=(1, 1, 1, 1, 1, -1))
    with pytest.raises(ValueError, match='columns'):
        load_mesh(_sphere_with_mp(tmp_path, np.ones((len(faces), 4))), ground=False)
    with pytest.raises(ValueError, match='rows'):
        load_mesh(_sphere_with_mp(tmp_path, np.ones((len(faces) - 1, 6))), ground=False)
