from __future__ import annotations

import numpy as np
import pytest

import menpo3d.io as m3io
from menpo.shape import ColouredTriMesh, TriMesh
from menpo.transform import Translation, UniformScale
from menpo3d.rasterize import (
    GLRasterizer,
    model_to_clip_transform,
    rasterize_barycentric_coordinate_images,
)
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
    bcoords, tri_indices = gl_rasterizer.rasterize_barycentric_coordinate_image(mesh)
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


def an_opencv_square(K, centre, z, half, facing_camera=True):
    # a square at depth z in OpenCV camera space (x right, y down, z forward) whose projection through K is
    # centred on pixel (row, column) = centre, half pixels across
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    row, col = centre
    x0, y0, s = (col - cx) * z / f, (row - cy) * z / f, half * z / f
    points = np.array(
        [
            [x0 - s, y0 - s, z],
            [x0 + s, y0 - s, z],
            [x0 + s, y0 + s, z],
            [x0 - s, y0 + s, z],
        ]
    )
    trilist = np.array([[0, 1, 2], [0, 2, 3]])
    normal = np.cross(points[1] - points[0], points[2] - points[0])
    if (normal[2] < 0) != facing_camera:
        trilist = trilist[:, ::-1]
    return ColouredTriMesh(points, trilist, colours=np.ones((4, 3)))


@pytest.mark.parametrize("principal_point", [(40.0, 30.0), (46.0, 39.0)])
def test_gl_draws_what_an_opencv_camera_sees_where_it_sees_it(
    gl_rasterizer, principal_point
):
    # a camera's intrinsic matrix and points in its frame: the square is drawn (facing the camera, not culled), the
    # right way up, around the pixel it projects to, and the rasterizer maps its centre to that pixel
    from menpo.transform import Homogeneous

    from menpo3d.rasterize.transform import opengl_clip_matrix

    width, height, f = 80, 60, 100.0
    cx, cy = principal_point
    K = np.array([[f, 0, cx, 0], [0, f, cy, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    r = GLRasterizer(width=width, height=height)
    r.projection_matrix = opengl_clip_matrix(
        Homogeneous(K), width, height, 1.0, 20.0
    ).h_matrix
    for centre in [(15, 20), (42, 61)]:
        square = an_opencv_square(K, centre, 5.0, 3.0)
        mask = r.rasterize_mesh(square).mask.pixels[0]
        rows, cols = np.nonzero(mask)
        assert len(rows) >= 36  # 6 x 6 pixel centres at least
        assert (
            abs(rows.mean() - centre[0]) <= 0.5 and abs(cols.mean() - centre[1]) <= 0.5
        )
        projected = r.model_to_image_transform.apply(
            square.points.mean(axis=0, keepdims=True)
        )[0]
        np.testing.assert_allclose(projected, centre, atol=1e-6)


def test_gl_and_cpu_barycentric_coordinates_agree(gl_rasterizer):
    # the same triangle at the same pixel centres, with the same barycentric coordinates, in the same order
    mesh = a_coloured_bunny()
    r = GLRasterizer(
        width=200, height=160, projection_matrix=model_to_clip_transform(mesh).h_matrix
    )
    bcoords_gl, tri_gl = r.rasterize_barycentric_coordinate_image(mesh)
    in_image = r.model_to_image_transform.apply(mesh)
    # depth: the CPU rasterizer keeps the smallest, GL the nearest in clip space
    clip = r.model_to_clip_transform.apply(mesh.points)
    bcoords_cpu, tri_cpu = rasterize_barycentric_coordinate_images(
        TriMesh(np.column_stack([in_image.points[:, :2], clip[:, 2]]), mesh.trilist),
        (160, 200),
    )
    gl_mask, cpu_mask = tri_gl.mask.pixels[0], tri_cpu.mask.pixels[0]
    both = gl_mask & cpu_mask
    assert both.sum() / (gl_mask | cpu_mask).sum() > 0.99
    same = both & (tri_gl.pixels[0] == tri_cpu.pixels[0])
    assert same.sum() / both.sum() > 0.99
    # GPUs snap vertices to a sub-pixel grid (typically 1/256 pixel): on triangles a few pixels across that is
    # about 1e-3 in barycentric coordinates (it halves as the resolution doubles). Half a pixel off, as the
    # image transform was, is 0.1 or more
    difference = np.abs(bcoords_gl.pixels[:, same] - bcoords_cpu.pixels[:, same])
    assert np.median(difference) < 5e-4
    assert np.percentile(difference, 99) < 5e-3


def test_the_near_and_far_planes_contain_the_mesh():
    from menpo.shape import PointCloud

    from menpo3d.rasterize.transform import estimate_near_and_far_planes

    # a sub-unit depth range, and a flat mesh at a whole-number depth: both rendered nothing
    for z in (np.array([0.3, 0.4, 0.5]), np.array([2.0, 2.0, 2.0])):
        points = np.column_stack([np.zeros(3), np.zeros(3), z])
        near, far = estimate_near_and_far_planes(PointCloud(points))
        assert 0 < near < z.min() and z.max() < far


def test_gl_textures_do_not_wrap_around(gl_rasterizer):
    # a quad filling the viewport, textured left half red and right half blue: the leftmost pixels are red (with
    # the texture repeating, they blended with the blue of the opposite edge)
    from menpo.image import Image
    from menpo.shape import TexturedTriMesh

    points = np.array([[-1.0, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
    tcoords = np.array([[0.0, 0], [1, 0], [1, 1], [0, 1]])
    pixels = np.zeros((3, 2, 2))
    pixels[0, :, 0] = 1
    pixels[2, :, 1] = 1
    quad = TexturedTriMesh(
        points, tcoords, Image(pixels), trilist=np.array([[0, 1, 2], [0, 2, 3]])
    )
    image = GLRasterizer(width=64, height=64).rasterize_mesh(quad)
    left = image.pixels[:, 32, 0]
    assert left[0] > 0.95 and left[2] < 0.05, left


def test_a_gl_rasterizer_whose_context_failed_is_deleted_quietly(monkeypatch) -> None:
    # __del__ runs for an object whose __init__ raised: it must not make (and fail to make) the lazy buffers, which
    # the garbage collector would run in the middle of whatever it interrupted (an import, on Windows CI)
    import gc
    import sys

    from menpo3d.rasterize import opengl

    def no_context():
        raise RuntimeError("no OpenGL here")

    monkeypatch.setattr(opengl, "create_context", no_context)
    raised = []
    monkeypatch.setattr(
        sys, "unraisablehook", lambda unraisable: raised.append(unraisable)
    )
    with pytest.raises(RuntimeError, match="no OpenGL"):
        opengl.GLRasterizer()
    gc.collect()
    assert raised == []


def test_a_gl_rasterizer_releases_only_the_buffers_it_made() -> None:
    from menpo3d.rasterize import opengl

    class Buffer:
        released = 0

        def release(self) -> None:
            Buffer.released += 1

    class Context:
        def renderbuffer(self, *args, **kwargs):
            raise AssertionError("__del__ made a buffer")

        depth_renderbuffer = framebuffer = renderbuffer

    r = opengl.GLRasterizer(opengl_context=Context())  # type: ignore[arg-type]
    r.__dict__["_rgba_renderbuffer"] = Buffer()  # as if one had been made
    r.__del__()
    assert Buffer.released == 1


def test_cpu_rasterizer_covers_the_pixels_on_a_triangles_far_edges():
    # a quad with corners at whole-number pixels: all of its 10 x 10 pixel centres (the box's end was exclusive:
    # 81 of them)
    quad = TriMesh(
        np.array([[0.0, 0, 1], [9, 0, 1], [9, 9, 1], [0, 9, 1]]),
        np.array([[0, 1, 2], [0, 2, 3]]),
    )
    yx, _, _ = cpu.rasterize_barycentric_coordinates(quad, (20, 20))
    assert len(yx) == 100 and yx.min() == 0 and yx.max() == 9


def test_cpu_rasterizer_leaves_no_holes_on_shared_edges():
    # a grid of triangles whose shared edges pass exactly through pixel centres
    n = 8
    grid = TriMesh.init_2d_grid((n, n))
    points = np.column_stack([grid.points * 3, np.ones(grid.n_points)])
    yx, _, _ = cpu.rasterize_barycentric_coordinates(
        TriMesh(points, grid.trilist), (40, 40)
    )
    side = 3 * (n - 1) + 1
    assert len(yx) == side * side


def perspective_triangle():
    # a triangle sloping from depth 1 to 10 in a perspective camera's frame (x right, y down, z forward)
    from menpo.shape import PointCloud

    from menpo3d.camera import PerspectiveProjection

    projection = PerspectiveProjection(100.0, (100, 100))
    X = np.array([[-0.4, -0.4, 1.0], [4.0, -0.4, 10.0], [-0.4, 4.0, 10.0]])
    return X, projection, projection.apply(PointCloud(X)).points


def depth_along_rays(X, rc, projection):
    # where each pixel's ray meets the triangle's plane (through the projection's principal point)
    normal = np.cross(X[1] - X[0], X[2] - X[0])
    f, (c_y, c_x) = projection.focal_length, projection.principal_point
    rays = np.column_stack(
        [(rc[:, 1] - c_x) / f, (rc[:, 0] - c_y) / f, np.ones(len(rc))]
    )
    return (X[0] @ normal) / (rays @ normal)


def test_perspective_correct_rasterization_gives_the_point_on_the_3d_triangle():
    X, projection, in_image = perspective_triangle()
    mesh = TriMesh(in_image, np.array([[0, 1, 2]]))
    yx, bcoords, _ = cpu.rasterize_barycentric_coordinates(
        mesh, (100, 100), perspective_correct=True
    )
    true_depth = depth_along_rays(X, yx.astype(float), projection)
    np.testing.assert_allclose(bcoords @ X[:, 2], true_depth, rtol=1e-9)
    np.testing.assert_allclose(bcoords.sum(axis=1), 1)
    # by default the coordinates are those of the pixel in the projected triangle (affine): far from the depth
    yx_affine, bcoords_affine, _ = cpu.rasterize_barycentric_coordinates(
        mesh, (100, 100)
    )
    assert np.array_equal(yx_affine, yx)
    assert np.abs(bcoords_affine @ X[:, 2] - true_depth).max() > 1


def test_perspective_correct_rasterization_keeps_the_nearer_surface():
    # a small triangle at depth 4 over the sloping one: in front of it where it is deeper than 4, behind it where
    # it is nearer (interpolating the depth itself in the image put the slope's surface wrongly behind)
    from menpo.shape import PointCloud

    X, projection, in_image = perspective_triangle()
    Y = np.array([[0.05, 0.05, 4.0], [0.9, 0.05, 4.0], [0.05, 0.9, 4.0]])
    both = TriMesh(
        np.vstack([in_image, projection.apply(PointCloud(Y)).points]),
        np.array([[0, 1, 2], [3, 4, 5]]),
    )
    yx, _, tri = cpu.rasterize_barycentric_coordinates(
        both, (100, 100), perspective_correct=True
    )
    small = TriMesh(both.points, np.array([[3, 4, 5]]))
    under_small = np.isin(
        yx[:, 0] * 100 + yx[:, 1],
        (lambda s: s[:, 0] * 100 + s[:, 1])(
            cpu.rasterize_barycentric_coordinates(small, (100, 100))[0]
        ),
    )
    slope_depth = depth_along_rays(X, yx[under_small].astype(float), projection)
    expected = np.where(slope_depth < 4.0, 0, 1)
    assert under_small.sum() > 10 and 0 < expected.sum() < len(expected)
    assert np.array_equal(tri[under_small], expected)


def test_a_shape_image_has_a_channel_per_coordinate():
    # the mesh's colour channels were used: a mesh of one-channel colours crashed
    from menpo3d.rasterize import (
        rasterize_shape_image_from_barycentric_coordinate_images,
    )

    mesh = ColouredTriMesh(
        a_triangle().points, a_triangle().trilist, colours=np.ones((3, 1))
    )
    bcoords, tri_indices = rasterize_barycentric_coordinate_images(mesh, (50, 50))
    shape_image = rasterize_shape_image_from_barycentric_coordinate_images(
        mesh, bcoords, tri_indices
    )
    assert shape_image.n_channels == 3


def test_gl_culls_back_faces_unless_asked_not_to(gl_rasterizer):
    from menpo.transform import Homogeneous

    from menpo3d.rasterize.transform import opengl_clip_matrix

    K = np.array([[100.0, 0, 40, 0], [0, 100, 30, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    clip = opengl_clip_matrix(Homogeneous(K), 80, 60, 1.0, 20.0).h_matrix
    away = an_opencv_square(K, (30, 40), 5.0, 3.0, facing_camera=False)
    assert (
        not GLRasterizer(width=80, height=60, projection_matrix=clip)
        .rasterize_mesh(away)
        .mask.pixels.any()
    )
    drawn = GLRasterizer(
        width=80, height=60, projection_matrix=clip, cull_backfaces=False
    ).rasterize_mesh(away)
    assert drawn.mask.pixels.sum() >= 36
