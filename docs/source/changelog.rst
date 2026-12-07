.. _changelog:

Changelog
#########

For releases before 0.10.0 see the `GitHub releases <https://github.com/menpo/menpo3d/releases>`_.

0.11.0 (unreleased)
-------------------

**Breaking changes.** menpo3d 0.11 needs **Python >= 3.11**, as menpo 0.13 does, and
**menpo >= 0.13**, whose PCA models never write to their own arrays (`#98`_):

- ``LucasKanadeMMFitter`` no longer deep-copies the morphable model for every scale: each
  scale gets a shallow copy whose shape and texture models are menpo's ``trim_components()``
  models (they share memory with the original and cannot change it). The model you pass is
  left as it is.
- ``MultilinearModel.n_active_components`` is **removed**. Use ``n_components`` (the sum) and
  the new ``trim_components(n)``, which takes a number per model or one number for the first
  model, as the old setter did.
- ``ShapeModel.project(n_components=k)`` projects onto ``model.trim_components(k)``. It used
  to set the number on the model and put it back afterwards (not restored if anything
  raised in between).

New:

- ``menpo3d.mesh.merge_duplicate_points(mesh, return_index=False)`` for a ``TriMesh``,
  ``ColouredTriMesh`` or ``TexturedTriMesh`` merges the points whose position, texture
  coordinates and colour are identical, keeping the texture seams (`#101`_). The OBJ
  importer **warns**, with the numbers, when texture coordinates or normals indexed
  differently from the vertices made every face corner its own point (as the VTK reader
  did, and datasets built against it index into those points, so the default is
  unchanged).
- ``non_rigid_icp``, ``active_non_rigid_icp`` and ``non_rigid_icp_generator`` take
  ``damping`` (default ``0.0``, nothing changes unless you ask), added to the diagonal of the
  normal equations of every solve: use it when the system is not positive definite, for
  example when many vertices have weight 0 (`#99`_).

Fixed:

- ``export_textured_mesh`` passes its keyword arguments (such as ``binary=True`` for a PLY)
  on to the mesh exporter. They were dropped.
- ``import_meshes`` loads the texture that sits next to a mesh, as ``import_mesh`` does, and
  ``textures=False`` now skips it. The argument was passed under a name the importers do not
  read, so no texture was ever loaded.
- NICP no longer hangs in a Jupyter notebook: hiding the prints of METIS closed
  ``sys.stdout``, which hangs in ipykernel 6. It redirects the file descriptor and restores
  it (`#99`_).
- The edge mask of NICP is about the boundary triangles of the *target*, as the nearest
  points are, and is a list of triangles, not a boolean mask compared with triangle numbers
  (`#100`_). Only ``mask_edges`` and ``prop_omitted_edges``, reported with every iteration,
  change; the result of NICP does not.
- Cameras (`#118`_): ``OrthographicProjection`` and ``PerspectiveProjection`` take a
  ``principal_point`` (row, column), which defaults to the image's centre,
  ``((height - 1) / 2, (width - 1) / 2)`` (the new ``menpo3d.camera.image_centre``): pixel ``i`` is
  centred at ``i`` in menpo and OpenCV, so ``(height / 2, width / 2)``, as before, was half a pixel
  off the centre. ``pinhole_intrinsic_matrix`` puts its principal point there too, so PnP and the
  cameras agree; a PnP translation moves by half a pixel's worth. Cameras pickled before keep their
  ``(height / 2, width / 2)``. ``PerspectiveProjection.init_from_2d_projected_shape`` is **removed**:
  it made an *orthographic* camera from a perspective PnP pose (347 pixels off); use
  ``PerspectiveCamera.init_from_2d_projected_shape``.
- ``solve_pnp`` gives OpenCV the initial translation as a column: flat, it gave a garbage pose even
  from the true one. It refuses fewer than 4 points, a different number of 2D and 3D points, and 3D
  points on a line, and its docstrings say the 2D points are (row, column).
- The OpenGL rasterizer (`#115`_):

  - ``opengl_clip_matrix`` (and ``opengl_clip_matrix_from_mesh``) draw what the camera sees the right
    way up, around the pixels it projects to, for any principal point. Both of the y terms had the
    wrong sign: by default the image came out upside down with the triangles that face the camera
    culled, and ``invert_y_axis=False`` was right only for a principal point at the image centre.
  - ``clip_to_image_transform`` (and so ``model_to_image_transform``) maps to menpo's pixel centres:
    it stretched clip space over ``width - 1`` pixels, up to half a pixel off what OpenGL draws.
  - ``rasterize_barycentric_coordinate_image`` rounds the triangle index it reads back, which it
    truncated: under perspective 41% of pixels had the triangle before. It returns
    ``(bcoords_image, tri_index_image)``, the order of the CPU
    ``rasterize_barycentric_coordinate_images`` (it was the other way round). With both fixes GL and
    CPU agree on the triangle at 99.9% of pixels.
  - ``estimate_near_and_far_planes`` leaves a margin around the mesh: it rounded the planes to
    whole numbers, so a mesh within a unit of the camera, or a flat one at a whole-number depth, was
    not drawn.
  - Textures are clamped at their edges; repeating blended the borders with the opposite edge.
  - The docstrings give the images' shapes as (height, width).
  - A rasterizer or shader program that is deleted releases only the OpenGL objects it made. It
    made the lazy buffers and programs in order to release them, and raised when the context had
    not been created (no OpenGL): run by the garbage collector during an import, that broke
    Python 3.11's import lock, and an unrelated import raised ``KeyError``.
- The CPU rasteriser (``rasterize_barycentric_coordinates`` and the functions built on it)
  uses bounded memory (`#114`_). It listed every pixel of every triangle's bounding box
  before keeping those in the image, so a mesh far larger than the image or far outside it
  (as a diverging fit makes it) asked for terabytes, and coordinates beyond the integers
  overflowed (``repeats may not contain negative values``). It now clips the boxes to the
  image and works through the triangles in chunks against a depth buffer the size of the
  image (``max_sites_per_chunk``); triangles with a vertex that is not finite are left out.
  The pixels, triangles and barycentric coordinates are the same as before.
- The CPU rasterizer covers the pixels on a triangle's far edges and leaves no holes on shared
  edges (`#116`_): a triangle's box ended exclusively at the ceiling of its extent, so a pixel
  centre on its far edge (a quad with whole-number corners covered 81 of its 100 pixels) was
  dropped, and a pixel centre exactly on an edge shared by two triangles could fall outside both to
  rounding. ``rasterize_barycentric_coordinates`` and ``rasterize_barycentric_coordinate_images``
  take ``perspective_correct`` (default ``False``, as before): for a perspective camera's depths it
  interpolates their reciprocal, which is what is linear in the image, for the depth test, and
  returns the barycentric coordinates of the point on the 3D triangle. Interpolating the depth
  itself kept the wrong surface where triangles overlap at different depths.
  ``rasterize_shape_image_from_barycentric_coordinate_images`` has a channel per coordinate: it took
  the mesh's colour channels, and crashed for one-channel colours.

Also fixed (`#97`_): ``mesh.view_landmarks()`` (and ``view_landmarks()`` on a point cloud) raised
``ValueError: Invalid RGBA argument: None`` unless a ``marker_colour`` was given. menpo passes
``None`` for a colour that was not chosen, and the 3D viewers did not accept it. ``None`` now
means the viewer's own default: red for markers, lines and meshes, black for the point numbers
and the normals. A colour that is given is used as before. The same code was in 0.10.0's
predecessors (the Mayavi viewers), so older versions are probably affected too.

**Type annotations** (`#104`_). Every function of menpo3d is annotated (97% of the parameters and 98% of the
return types; the rest are ``*args`` and ``**kwargs`` that pass through, and the moderngl objects that have no
usable types) and ``mypy`` (``disallow_untyped_defs``) runs in CI against the types of menpo 0.13. The flags that
change what a function returns are overloaded (``non_rigid_icp``, ``active_non_rigid_icp``, ``import_meshes``,
``import_landmark_files``, ``merge_duplicate_points``).
The models are typed by their instances (`#111`_). A morphable model's shape model, and the model of
``active_non_rigid_icp``, is a ``PCAModel`` or a ``MultilinearModel`` (generic, as menpo's PCA models are) of any kind
of ``TriMesh``: a model of ``ColouredTriMesh`` is a ``PCAModel[ColouredTriMesh]``, not a ``PCAModel[TriMesh]``, and
NICP gives back the kind of mesh it deforms. A ``ColouredMorphableModel``'s ``instance()`` and ``random_instance()``
are typed ``ColouredTriMesh``, a ``TexturedMorphableModel``'s ``TexturedTriMesh`` (they were the union of both). A textured model's texture model is a ``PCAModel[Image]``, and
``import_lsfm_model`` gives a ``PCAModel[TriMesh]``.
``ShapeModel`` is generic in the same way (`#113`_), and masked (``mask_points``, ``mask_dims``) it is a model of
``PointCloud``. ``fit_from_shape(init_shape_params_from_lms=True)`` raises a ``ValueError`` for a morphable model whose
shape model is a ``MultilinearModel``, which it cannot mask (it was an ``AttributeError``).

**Bugs fixed** (`#105`_). ``check_multi_scale_param`` raised an ``AttributeError`` (``collections.Iterable``
is gone since Python 3.10) instead of its ``ValueError``; the ``.pts3`` importer was the docstring of ``pts_importer``
(a ``str``), not an importer; ``mjson_importer`` had ``texture_resolver=True`` as its default (a ``TypeError`` when
called directly) and wrapped ``tcoords`` in a tuple; ``PerspectiveCamera.init_from_2d_projected_shape`` gave
``focal_length=None`` to the projection of the camera it returned (it is now the default of the intrinsic matrix,
the larger side of the image); ``Result.view_gt_mesh`` checked for the initial mesh instead of the ground truth one;
and ``Result.final_error`` / ``initial_error`` had no default for ``compute_error``, so ``str(result)`` raised a
``TypeError`` for any result with a ground truth mesh.

The package ships ``py.typed`` (`#106`_): mypy and other type checkers use its annotations in the code that
uses it.

CI tests Python 3.11 and 3.15, and runs ``mypy`` and ``ty`` (a second type checker) on each of them. The
``test_export_landmark_ljson`` test writes a real file and reads it back, instead of expecting menpo to call
``json.dump``, which menpo 0.13 no longer does.

The CPU rasterizer gives its masked images their mask as an array, not a ``BooleanImage`` (`#108`_): menpo is making
``BooleanImage`` a deprecated name for an ``Image`` of ``bool`` pixels (menpo/menpo#923). The images are the same,
with menpo 0.13 before and after that change.

**Deprecated** (`#112`_). The closest point and barycentric coordinates of meshes moved into menpo
(menpo/menpo#929): ``snap_pointcloud_to_surface``, ``barycentric_coordinates_of_pointcloud``,
``barycentric_coordinate_interpolation``, ``project_barycentric_coordinates`` and
``sample_texture_with_barycentric_coordinates`` are methods of menpo's meshes, which ``import menpo3d`` no longer
adds, and ``ClosestPointLocator`` is in ``menpo.shape.mesh.closest_point``. ``menpo3d.barycentric`` and
``menpo3d.closest_point`` still work but warn (a ``MenpoDeprecationWarning``) and call menpo's, and are no longer in
the API docs. Composing menpo's homogeneous transforms needs no casts (menpo/menpo#927).

Github Pull Requests
....................
- `#118`_ The principal point is the image's centre; PnP starts from its initial pose (@patricksnape)
- `#115`_ The OpenGL rasterizer draws upright, at menpo's pixel centres, with the right triangles (@patricksnape)
- `#116`_ The CPU rasterizer covers edges, leaves no holes, and can interpolate for a perspective camera (@patricksnape)
- `#114`_ The CPU rasteriser uses bounded memory (@patricksnape)
- `#113`_ Type ShapeModel by its shapes, and check the shape model before masking it (@patricksnape)
- `#112`_ Use menpo's barycentric methods; deprecate menpo3d.barycentric and menpo3d.closest_point (@patricksnape)
- `#108`_ The CPU rasterizer builds its masks without BooleanImage (@patricksnape)
- `#106`_ Ship ``py.typed``, so that type checkers use the annotations (@patricksnape)
- `#104`_ Annotate every function and check the types in CI (@patricksnape)
- `#105`_ Fix six bugs found while typing (@patricksnape)
- `#98`_ Use menpo's trimmed PCA models (fitter, MultilinearModel, ShapeModel.project) (@patricksnape)
- `#99`_ NICP: do not close sys.stdout, add a stability factor to the solve (@patricksnape)
- `#100`_ NICP: the edge mask is about the boundary triangles of the target (@patricksnape)
- `#101`_ Warn on an OBJ with one point per face corner, and add merge_duplicate_points (@patricksnape)
- `#97`_ Draw with the default colour when menpo passes None, so that view_landmarks works (@patricksnape)

.. _#97: https://github.com/menpo/menpo3d/pull/97
.. _#98: https://github.com/menpo/menpo3d/pull/98
.. _#105: https://github.com/menpo/menpo3d/pull/105
.. _#106: https://github.com/menpo/menpo3d/pull/106
.. _#108: https://github.com/menpo/menpo3d/pull/108
.. _#104: https://github.com/menpo/menpo3d/pull/104
.. _#99: https://github.com/menpo/menpo3d/pull/99
.. _#100: https://github.com/menpo/menpo3d/pull/100
.. _#101: https://github.com/menpo/menpo3d/pull/101
.. _#111: https://github.com/menpo/menpo3d/pull/111
.. _#112: https://github.com/menpo/menpo3d/pull/112
.. _#118: https://github.com/menpo/menpo3d/pull/118
.. _#115: https://github.com/menpo/menpo3d/pull/115
.. _#116: https://github.com/menpo/menpo3d/pull/116
.. _#114: https://github.com/menpo/menpo3d/pull/114
.. _#113: https://github.com/menpo/menpo3d/pull/113

0.10.0 (2026/11/21)
-------------------

menpo3d no longer depends on VTK or Mayavi. The 3D viewers are rewritten on
moderngl, and the mesh importers, closest point queries and occlusion are pure
NumPy and SciPy.

**New viewers.** ``mesh.view()``, ``landmarks.view()`` and the other ``view``
methods keep their API (the same viewer classes, constructor arguments and
``render()`` options, ``figure_id``/``new_figure``, ``save_figure``,
``renderer_settings``) but draw with one moderngl renderer, so every output
shows the same pixels:

- offline, to a PNG (``save_figure``), with no extra dependencies;
- in a Jupyter notebook as an interactive widget (rotate, pan, zoom, click to
  pick a triangle), with H.264 video while the camera moves and a lossless
  still when it stops;
- in a native window (moderngl-window on GLFW), falling back to a browser
  window when there is no display;
- in a browser window, which also works over SSH with a forwarded port.

The streaming part is the separate
`scene-streamer <https://github.com/menpo/scene-streamer>`_ package. There is a
screen-space colour bar and statistics text, a height-field
``SurfaceViewer3d`` (the old ``mlab.surf``), ``Figure.reset_camera``, and a
camera pose that can be read and set (``figure.get_pose()``,
``figure.set_pose(**pose)``) so a view placed with the mouse can be reused for
offline rendering.

**Breaking: Mayavi and VTK are gone.**

- ``menpo3d[mayavi]`` and the ``vtk`` extra no longer exist, and
  ``MENPO3D_VIEWER=mayavi`` is ignored with a warning. ``%matplotlib qt`` is no
  longer needed.
- The viewers come from new extras: ``menpo3d[viz]`` (everything, including
  H.264), ``menpo3d[viz_notebook]`` (notebook widget and browser window, JPEG
  frames), ``menpo3d[viz_h264]`` (H.264 video, PyAV) and
  ``menpo3d[viz_native_window]``. Offline rendering needs none of them.
- ``menpo3d.vtkutils`` (``trimesh_to_vtk``, ``trimesh_from_vtk``,
  ``VTKClosestPointLocator``) is removed. Use
  ``menpo3d.closest_point.ClosestPointLocator``, an exact NumPy/SciPy closest
  point on a mesh that ``snap_pointcloud_to_surface``,
  ``barycentric_coordinates_of_pointcloud`` and NICP now use.

**Importers.** OBJ, PLY, STL and VRML 2.0 are read without VTK. They reproduce
what the VTK importers returned (point order, duplicated points, unused
vertices, triangle order and which diagonal a quad is split on), because
existing datasets are built against those point lists. Polygons are
retriangulated like ``vtkTriangleFilter`` did, and a warning is raised every
time. Differences you may notice:

- malformed input that VTK accepted now raises ``ValueError`` (out-of-range or
  negative face indices, a PLY without ``end_header``, a truncated ASCII PLY);
  binary STL is read to the end and must be whole facets;
- an OBJ with materials but no texture coordinates, given a texture, is a
  ``TriMesh``; VTK gave a ``TexturedTriMesh`` with all ``-1`` coordinates;
- a byte order mark in an OBJ is skipped (VTK lost the first vertex); VRML
  numbers such as ``.5`` are read correctly (VTK read them as 0);
- VRML primitives (``Box``, ``Cone``, ``Cylinder``, ``Sphere``),
  ``ElevationGrid`` and ``Extrusion`` are not supported.

**Fixes.** ``per_vertex_occlusion_accurate`` reused the first ray's hit for
every vertex; it now casts every ray. The PLY exporter no longer segfaults on
float64 texture coordinates. ``scipy`` is now declared as a dependency.

Github Pull Requests
....................
- `#92`_ Move closest point, occlusion and PLY export off VTK (@patricksnape)
- `#93`_ Import OBJ, PLY, STL and VRML without VTK (same topology), make VTK and Mayavi optional (@patricksnape)
- `#94`_ moderngl viewer: notebook widget, browser and native window, replacing Mayavi rendering (@patricksnape)
- `#95`_ Remove the Mayavi viewers (menpo3d 0.10) (@patricksnape)

.. _#92: https://github.com/menpo/menpo3d/pull/92
.. _#93: https://github.com/menpo/menpo3d/pull/93
.. _#94: https://github.com/menpo/menpo3d/pull/94
.. _#95: https://github.com/menpo/menpo3d/pull/95
