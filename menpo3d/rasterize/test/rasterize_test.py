from __future__ import annotations

import numpy as np
import pytest

import menpo3d.io as m3io
from menpo.shape import ColouredTriMesh, TriMesh
from menpo.transform import Translation, UniformScale
from menpo3d.rasterize import GLRasterizer, rasterize_barycentric_coordinate_images
from menpo3d.rasterize import cpu


def a_triangle():
    return TriMesh(
        np.array([[10, 10, 1], [40, 10, 1], [10, 40, 1.0]]), np.array([[0, 1, 2]])
    )


def test_cpu_rasterizes_a_triangle():
    # np.product, used to count the pixels to check, was removed in NumPy 2
    bcoords, tri_indices = rasterize_barycentric_coordinate_images(
        a_triangle(), (50, 50)
    )
    mask = bcoords.mask.pixels[0]
    area = 30 * 30 / 2
    assert area <= mask.sum() <= area + 4 * 30  # the area plus the edge pixels
    assert np.allclose(bcoords.pixels.sum(axis=0)[mask], 1)
    assert np.all(tri_indices.pixels[0][mask] == 0)


def pixels_to_check_with_loops(start, end):
    locations, tri_indices = [], []
    for i, ((sx, sy), (ex, ey)) in enumerate(zip(start, end)):
        for x in range(sx, ex):
            for y in range(sy, ey):
                locations.append((x, y))
                tri_indices.append(i)
    return np.array(locations).reshape(-1, 2), np.array(tri_indices, dtype=int)


def test_pixels_to_check_matches_plain_loops():
    rng = np.random.RandomState(0)
    start = rng.randint(0, 20, size=(40, 2))
    end = start + rng.randint(0, 6, size=(40, 2))  # including empty boxes
    n_pixels = int(np.prod(end - start, axis=1).sum())
    got = cpu.pixels_to_check(start, end, n_pixels)
    for have, want in zip(got, pixels_to_check_with_loops(start, end)):
        assert np.array_equal(have, want)


def test_pixels_to_check_with_nothing_to_check():
    empty = np.zeros((3, 2), dtype=int)
    locations, tri_indices = cpu.pixels_to_check(empty, empty, 0)
    assert locations.shape == (0, 2) and tri_indices.shape == (0,)


def overlapping_triangles(n=40, shape=(30, 40), seed=0):
    # triangles of many sizes, overlapping, some partly or wholly outside the image, at different depths
    rng = np.random.RandomState(seed)
    centres = rng.uniform(-10, 50, (n, 1, 2))
    points = (centres + rng.uniform(-12, 12, (n, 3, 2))).reshape(-1, 2)
    depths = rng.uniform(1, 10, len(points))
    return TriMesh(np.column_stack([points, depths]), np.arange(3 * n).reshape(n, 3))


def rasterize_with_loops(mesh, shape):
    # at every pixel, the containing triangle of smallest depth: one pixel and one triangle at a time
    tri = np.full(shape, -1)
    depth = np.full(shape, np.inf)
    for t, (a, b, c) in enumerate(mesh.points[mesh.trilist]):
        T = np.array([b[:2] - a[:2], c[:2] - a[:2]]).T
        for r in range(shape[0]):
            for col in range(shape[1]):
                beta, gamma = np.linalg.solve(T, np.array([r, col]) - a[:2])
                if beta >= 0 and gamma >= 0 and beta + gamma <= 1:
                    z = (1 - beta - gamma) * a[2] + beta * b[2] + gamma * c[2]
                    if z < depth[r, col]:
                        depth[r, col], tri[r, col] = z, t
    return tri


def test_cpu_rasterizer_keeps_the_nearest_triangle_at_every_pixel():
    mesh = overlapping_triangles()
    yx, bcoords, tri_indices = cpu.rasterize_barycentric_coordinates(mesh, (30, 40))
    expected = rasterize_with_loops(mesh, (30, 40))
    got = np.full((30, 40), -1)
    got[yx[:, 0], yx[:, 1]] = tri_indices
    assert np.array_equal(got, expected)
    # row-major order, and barycentric coordinates that reproduce the pixel
    assert np.all(np.diff(yx[:, 0] * 40 + yx[:, 1]) > 0)
    corners = mesh.points[mesh.trilist[tri_indices]][..., :2]
    assert np.allclose(np.einsum("nv,nvd->nd", bcoords, corners), yx)


def test_cpu_rasterizer_gives_the_same_in_chunks():
    mesh = overlapping_triangles(seed=1)
    whole = cpu.rasterize_barycentric_coordinates(mesh, (30, 40))
    for chunk in (1, 7, 500):
        chunked = cpu.rasterize_barycentric_coordinates(
            mesh, (30, 40), max_sites_per_chunk=chunk
        )
        for x, y in zip(whole, chunked):
            assert np.array_equal(x, y)


def test_cpu_rasterizer_memory_does_not_grow_with_the_mesh(monkeypatch):
    # a mesh blown up far beyond the image (as a diverging fit makes it) is examined only where it meets the
    # image, a chunk at a time: the boxes were enumerated whole, which asked for terabytes
    mesh = overlapping_triangles()
    huge = TriMesh(mesh.points * [1e12, 1e12, 1], mesh.trilist)
    examined = []
    pixels_to_check = cpu.pixels_to_check

    def counting(start, end, n_pixels):
        examined.append(n_pixels)
        return pixels_to_check(start, end, n_pixels)

    monkeypatch.setattr(cpu, "pixels_to_check", counting)
    cpu.rasterize_barycentric_coordinates(huge, (30, 40), max_sites_per_chunk=2000)
    assert max(examined) <= max(2000, 30 * 40)
    assert sum(examined) <= len(mesh.trilist) * 30 * 40


def test_cpu_rasterizer_leaves_out_triangles_that_are_not_finite():
    mesh = overlapping_triangles()
    points = mesh.points.copy()
    points[0] = np.nan  # the first triangle
    points[3] = [np.inf, 5, 1]  # the second
    yx, bcoords, tri_indices = cpu.rasterize_barycentric_coordinates(
        TriMesh(points, mesh.trilist), (30, 40)
    )
    assert not np.isin(tri_indices, [0, 1]).any()
    assert np.isfinite(bcoords).all()


def test_cpu_rasterizer_with_a_mesh_outside_the_image():
    mesh = TriMesh(a_triangle().points + [500, -500, 0], a_triangle().trilist)
    yx, bcoords, tri_indices = cpu.rasterize_barycentric_coordinates(mesh, (50, 50))
    assert yx.shape == (0, 2) and bcoords.shape == (0, 3) and tri_indices.shape == (0,)


def a_coloured_bunny():
    bunny = m3io.import_builtin_asset.bunny_obj()
    centred = Translation(-bunny.centre()).apply(bunny)
    # into the [-1, 1] clip volume of the default (identity) camera
    scaled = UniformScale(0.9 / np.abs(centred.points).max(), 3).apply(centred)
    colours = np.random.RandomState(0).rand(scaled.n_points, 3)
    return ColouredTriMesh(scaled.points, scaled.trilist, colours=colours)


@pytest.fixture(scope="module")
def gl_rasterizer():
    moderngl = pytest.importorskip("moderngl")
    try:
        return GLRasterizer(width=96, height=96)
    except Exception as error:  # no OpenGL on this machine
        pytest.skip(f"no OpenGL context: {error}")


def test_gl_rasterizes_a_coloured_mesh(gl_rasterizer):
    image = gl_rasterizer.rasterize_mesh(a_coloured_bunny())
    assert image.shape == (96, 96)
    assert image.n_channels == 3
    assert 0.1 < image.mask.pixels.mean() < 0.9


def test_gl_barycentric_coordinate_image(gl_rasterizer):
    # this raised "Unknown mesh type": the mesh was converted to a plain TriMesh
    mesh = a_coloured_bunny()
    tri_indices, bcoords = gl_rasterizer.rasterize_barycentric_coordinate_image(mesh)
    mask = tri_indices.mask.pixels[0]
    assert mask.sum() > 1000
    assert np.all(tri_indices.pixels[0][mask] < mesh.n_tris)
    assert np.allclose(bcoords.pixels.sum(axis=0)[mask], 1, atol=1e-4)


def test_gl_and_cpu_cover_the_same_pixels(gl_rasterizer):
    mesh = a_coloured_bunny()
    gl_mask = gl_rasterizer.rasterize_mesh(mesh).mask.pixels[0]
    in_image = gl_rasterizer.model_to_image_transform.apply(mesh)
    cpu_mask = rasterize_barycentric_coordinate_images(in_image, (96, 96))[
        0
    ].mask.pixels[0]
    intersection = (gl_mask & cpu_mask).sum()
    union = (gl_mask | cpu_mask).sum()
    assert intersection / union > 0.95
