.. _changelog:

Changelog
#########

For releases before 0.10.0 see the `GitHub releases <https://github.com/menpo/menpo3d/releases>`_.

0.11.0 (2026/12/10)
-------------------

**Upgrading from 0.10.** Every change that can break your code or change your
results, in one line each; the details follow.

*Requirements:* **Python 3.11 or newer** and **menpo 0.13 or newer** (`#98`_,
`#109`_). Fitting a 3D Morphable Model needs **menpofit 0.9** (below).

*Code that stops working, or does something else:*

- **3D Morphable Model fitting moved to menpofit** (``menpofit.morphable_model``,
  ``pip install menpofit[3d]``): ``LucasKanadeMMFitter``, its algorithms,
  ``menpo3d.result``, ``menpo3d.morphablemodel.result`` and ``menpo3d.checks`` are
  removed (`#127`_).
- ``MultilinearModel.n_active_components`` is removed: use ``trim_components(n)``
  (`#98`_).
- ``MultilinearModel.project`` takes ``instance`` (was ``v``) and fits the weights
  of every model (`#128`_).
- ``rasterize_barycentric_coordinate_image`` returns ``(bcoords_image,
  tri_index_image)``, the other way round from before (`#115`_).
- ``opengl_clip_matrix`` (and ``opengl_clip_matrix_from_mesh``) draw the image the
  right way up, with the default ``invert_y_axis``, for any principal point: code
  that flipped the image, or passed ``invert_y_axis=False``, needs changing (`#115`_).
- ``rasterize_shape_image_from_barycentric_coordinate_images`` gives a channel per
  coordinate (it took the mesh's colour channels) (`#116`_).
- The cameras' default principal point is the image's centre,
  ``((height - 1) / 2, (width - 1) / 2)``, half a pixel from where it was, and
  changing ``height`` or ``width`` no longer moves it: a rescaled camera needs its
  ``principal_point`` set (`#118`_).
- ``PerspectiveProjection.init_from_2d_projected_shape`` is removed: use
  ``PerspectiveCamera.init_from_2d_projected_shape`` (`#118`_).
- ``per_vertex_occlusion`` looks from -z (it looked from +z), and its
  ``err_proportion`` defaults to ``1e-2`` (was ``1e-4``) (`#123`_).
- NICP raises a ``ValueError`` when the source's triangles wind the other way from
  the target's (`#130`_), and uses every CPU by default (``workers=-1``, the same
  results) (`#131`_). scikit-sparse older than 0.5 is not used: NICP falls back to
  SciPy (`#122`_).
- Importing meshes (`#107`_, `#120`_): ``import_meshes`` loads the texture next to
  each mesh; ``import_mesh`` and ``import_meshes`` attach the ``.lm3``, ``.pts3``,
  ``.bnd`` and ``.lan`` landmarks next to a mesh, in a group named after the file
  type (``LM3``...); ``.pts3`` landmarks are 3D, as written; PLY colours are in
  [0, 1]; WRL colours follow ``colorIndex``.

*Results that change:* the GL rasterizer's triangle index and the CPU
rasterizer's coverage of edges (`#115`_, `#116`_), PnP translations (half a pixel,
`#118`_), and NICP with ``damping``, its ``lm_err`` and active NICP (`#125`_).

*Deprecated, still working with a* ``MenpoDeprecationWarning``:
``menpo3d.barycentric`` and ``menpo3d.closest_point``, which moved into menpo
(`#112`_). Their mesh methods are menpo's own, and ``import menpo3d`` no longer
adds them.

*Type checkers only:* every function is annotated and the models are generic in
their instances (`#104`_, `#111`_, `#113`_).

**menpo 0.13**, whose PCA models never write to their own arrays (`#98`_):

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

**Breaking: 3D Morphable Model fitting moved to menpofit** (``menpofit.morphable_model``, ``pip install
menpofit[3d]``) (`#127`_). ``LucasKanadeMMFitter``, the algorithms ``SimultaneousForwardAdditive`` and
``WibergForwardAdditive``, the fitting results ``menpo3d.result`` and ``menpo3d.morphablemodel.result``, and
``menpo3d.checks`` (which only the fitter used) are removed. The models (``ColouredMorphableModel``,
``TexturedMorphableModel``, ``ShapeModel``, ``MultilinearModel``), the cameras and the rasterizer stay:
``menpofit.morphable_model`` fits menpo3d's ``ColouredMorphableModel`` with its cameras.

NICP's ``workers`` (below) is given to menpo 0.13's ``ClosestPointLocator`` (menpo/menpo#977) (`#131`_).

New:

- NICP finds the target's nearest points with every CPU (`#131`_): ``non_rigid_icp``,
  ``active_non_rigid_icp`` and ``non_rigid_icp_generator`` take ``workers`` (``-1``, the default, uses
  every CPU; ``1`` finds them in turn), given to menpo's ``ClosestPointLocator``. A fit of a 53,215-vertex
  face took 33.6 s against 39.1 s with one worker, and the fits are identical.
- Without scikit-sparse, NICP's solves are about 4.5x faster (`#121`_): the normal equations are
  symmetric positive definite, and are now factorised as such (SuperLU in symmetric mode, with the
  ``MMD_AT_PLUS_A`` symmetric fill-reducing ordering and no pivoting). ``spsolve``'s general LU took
  38-46 s for a solve on the 53,349-vertex builtin template, against 8.5-8.9 s, for the same solution
  to 1e-10.
- NICP keeps CHOLMOD's analysis across its iterations (`#122`_): ``FactorCache`` analyses the
  systems' sparsity once and refactorises each iteration's values on it. Template onto james: 90 s,
  against 190 s with SciPy's symmetric SuperLU (`#121`_) and 770 s with ``spsolve``.
- NICP solves the systems within a stiffness stage by conjugate gradients, preconditioned with the
  stage's factorisation and started from the last solution (`#124`_): a whole fit is 14-18% faster,
  with the same correspondence error to 1e-4 mm. ``FactorCache`` takes ``cg_max_iters`` (default
  ``15``; ``0`` factorises every system) and ``cg_rtol`` (default ``1e-6``).
- ``non_rigid_icp``, ``active_non_rigid_icp`` and ``non_rigid_icp_generator`` take
  ``exclude_boundary`` (default ``False``, as before), which leaves out of each solve the vertices whose
  nearest point is on the target's boundary: for a target that covers only part of the source (`#125`_).
  On faces with a quarter cut away, the mean correspondence error over the part they cover went from
  5.44 to 3.20 mm.
- PLY export keeps a ``ColouredTriMesh``'s colours, as 8-bit ``red``, ``green`` and ``blue`` (and
  ``alpha`` for four channels; one grey channel is written as all three) (`#129`_). Exporting one to OBJ
  warns that the colours are left out (OBJ has no standard per-vertex colour); both lost them silently.
- ``GLRasterizer`` takes ``cull_backfaces`` (default ``True``, as before) (`#123`_).
- ``MultilinearModel`` is exported from ``menpo3d.morphablemodel`` (it was importable only from
  ``menpo3d.morphablemodel.multilinear_model``) (`#132`_).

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
  on to the mesh exporter. They were dropped (`#107`_).
- ``import_meshes`` loads the texture that sits next to a mesh, as ``import_mesh`` does, and
  ``textures=False`` now skips it (`#107`_). The argument was passed under a name the importers do not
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
- Mesh landmarks and colours (`#120`_):

  - ``import_mesh`` and ``import_meshes`` attach the ``.lm3``, ``.pts3``, ``.bnd`` and ``.lan``
    files next to a mesh: ``import_mesh`` read the files it found with menpo's *image* landmark
    importers and raised, and ``import_meshes`` used menpo's image landmark resolver, which found
    none. menpo3d's ``same_name_landmark``, now the default of ``import_meshes`` and
    ``import_landmark_file``, names a file's single group after its type (``LM3``, ``BND``...).
  - ``.pts3`` landmarks are 3D and as written: menpo's 2D PTS importer kept two coordinates and
    subtracted 1 from them.
  - PLY colours are in [0, 1] whatever their type: float colours were cast to 8-bit integers and
    then divided by 255, nearly black.
  - WRL colours follow ``colorIndex`` (they were taken in the points' order), and per-face colours
    (``colorPerVertex FALSE``) are left out with a warning instead of being put on the vertices.
    Where the texture coordinates make each face corner a point of its own, the points keep their
    vertex's colour (the colours were dropped).
- ``per_vertex_occlusion`` (and ``extract_per_vertex_colour_with_occlusion``) works and agrees with
  ``per_vertex_occlusion_accurate`` (`#123`_). It always crashed (a float image height); it compared
  a squared distance with a threshold in units of length, so what was visible depended on the
  mesh's scale; it looked from +z where the accurate version looks from -z, and culled back faces,
  so it depended on the triangles' winding; and at the mesh's edges its interpolated surface mixed
  the background in. It now looks from -z (the smaller z nearer, as the CPU rasterizer and meshes in
  an image), whatever the winding, compares a distance (``err_proportion`` defaults to ``1e-2`` of
  the mesh's z range; it was ``1e-4``), and takes the surface at the nearest of the four surrounding
  pixels the mesh covers. It agrees with the accurate version on every vertex of stacked grids and
  on 99% of the bunny's.
- NICP works with scikit-sparse 0.5 (`#122`_). scikit-sparse 0.5 removed ``cholesky_AAt``, so NICP
  silently fell back to SciPy, warning that SuiteSparse was not installed. It now uses
  ``CholeskyFactor``. scikit-sparse < 0.5 is no longer supported: with it, NICP falls back to SciPy.
- NICP (`#125`_): ``damping`` pulls the transforms towards the identity (it leaves the deformation as
  it is), not towards zero, which collapsed it; a vertex in no triangle no longer makes the system's
  blocks too narrow to stack; two landmarks on one vertex both count (the second had an empty row);
  ``lm_err`` is the landmarks' mean distance in the target's units (it was a sum of per-coordinate
  absolute values in the normalised frame); active NICP projects onto the model in the model's frame
  (in the target's, it was right only for a target already in the model's frame). Without
  ``damping`` or ``exclude_boundary``, a fit is unchanged.
- NICP raises a ``ValueError`` when the source's triangles wind the other way from the target's
  (`#130`_), saying how to reverse them: every vertex had no weight, and the solve failed as singular
  (or, with landmarks, followed the landmarks only).
- ``MultilinearModel.project`` fits every model's weights, by least squares from the sum of their
  means (`#128`_): it subtracted only the first model's mean and gave the others zero weights, so
  ``project(instance(w))`` did not give back ``w``. Its argument is named ``instance`` (it was ``v``).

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

CI tests Python 3.11 and 3.15, and runs ``mypy`` and ``ty`` (a second type checker) on each of them (`#109`_). The
``test_export_landmark_ljson`` test writes a real file and reads it back, instead of expecting menpo to call
``json.dump``, which menpo 0.13 no longer does. The type check resolves every import of a menpo package: it no
longer lets ``menpowidgets``, ``mayavi`` and ``vtk`` go unresolved (`#110`_).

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

**Documentation.** Every public class and function has its API page (`#132`_): ``menpo3d.mesh`` is generated
with the rest, and ``camera.image_centre``, ``visualize.Renderer3d`` and ``visualize.SurfaceViewer3d`` have pages.
CI builds the docs with ``-W``, so any warning fails it, and its workflow file parses again (`#133`_). The links
point at https://menpo.github.io, as menpo.org no longer serves the Menpo website (`#102`_).

Module-level imports go at the top of the file, which ruff checks (``E402``) (`#126`_). The OBJ, STL and
triangulation modules' docstrings are their docstrings (``__doc__`` was ``None``).

Github Pull Requests
....................
- `#127`_ Remove the 3D Morphable Model fitting: it is menpofit.morphable_model (@patricksnape)
- `#131`_ NICP finds the nearest points with every CPU (@patricksnape)
- `#133`_ CI's workflow file parses again: quote the docs step's name (@patricksnape)
- `#132`_ Every public class and function has its API page, and CI fails on any docs warning (@patricksnape)
- `#130`_ NICP says when the source's triangles wind the other way from the target's (@patricksnape)
- `#128`_ MultilinearModel.project fits every model's weights (@patricksnape)
- `#129`_ PLY export keeps a ColouredTriMesh's colours; OBJ export says it leaves them out (@patricksnape)
- `#125`_ NICP fixes: damping, landmarks, lm_err, active NICP's frame, an unreferenced vertex, exclude_boundary (@patricksnape)
- `#126`_ Module-level imports go at the top of the file (ruff E402) (@patricksnape)
- `#124`_ NICP solves within a stiffness stage by conjugate gradients (@patricksnape)
- `#120`_ Mesh landmark files are attached, .pts3 is 3D, PLY float and WRL indexed colours are right (@patricksnape)
- `#121`_ NICP's scipy fallback factorises the normal equations as symmetric: 4.5x faster (@patricksnape)
- `#123`_ Rendered per-vertex occlusion works and agrees with the accurate one (@patricksnape)
- `#122`_ NICP uses scikit-sparse 0.5's CHOLMOD and keeps its analysis across iterations: 8.6x faster (@patricksnape)
- `#118`_ The principal point is the image's centre; PnP starts from its initial pose (@patricksnape)
- `#115`_ The OpenGL rasterizer draws upright, at menpo's pixel centres, with the right triangles (@patricksnape)
- `#116`_ The CPU rasterizer covers edges, leaves no holes, and can interpolate for a perspective camera (@patricksnape)
- `#114`_ The CPU rasteriser uses bounded memory (@patricksnape)
- `#113`_ Type ShapeModel by its shapes, and check the shape model before masking it (@patricksnape)
- `#112`_ Use menpo's barycentric methods; deprecate menpo3d.barycentric and menpo3d.closest_point (@patricksnape)
- `#111`_ Type the models by their instances (@patricksnape)
- `#110`_ Resolve every import of a menpo package in the type check (@patricksnape)
- `#109`_ Require Python 3.11; check types with ty and on every tested Python (@patricksnape)
- `#108`_ The CPU rasterizer builds its masks without BooleanImage (@patricksnape)
- `#107`_ Fix export_textured_mesh options and import_meshes textures (@patricksnape)
- `#106`_ Ship ``py.typed``, so that type checkers use the annotations (@patricksnape)
- `#104`_ Annotate every function and check the types in CI (@patricksnape)
- `#105`_ Fix six bugs found while typing (@patricksnape)
- `#102`_ Point the links at menpo.github.io (@patricksnape)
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
.. _#102: https://github.com/menpo/menpo3d/pull/102
.. _#107: https://github.com/menpo/menpo3d/pull/107
.. _#109: https://github.com/menpo/menpo3d/pull/109
.. _#110: https://github.com/menpo/menpo3d/pull/110
.. _#120: https://github.com/menpo/menpo3d/pull/120
.. _#121: https://github.com/menpo/menpo3d/pull/121
.. _#122: https://github.com/menpo/menpo3d/pull/122
.. _#123: https://github.com/menpo/menpo3d/pull/123
.. _#124: https://github.com/menpo/menpo3d/pull/124
.. _#125: https://github.com/menpo/menpo3d/pull/125
.. _#126: https://github.com/menpo/menpo3d/pull/126
.. _#127: https://github.com/menpo/menpo3d/pull/127
.. _#128: https://github.com/menpo/menpo3d/pull/128
.. _#129: https://github.com/menpo/menpo3d/pull/129
.. _#130: https://github.com/menpo/menpo3d/pull/130
.. _#131: https://github.com/menpo/menpo3d/pull/131
.. _#132: https://github.com/menpo/menpo3d/pull/132
.. _#133: https://github.com/menpo/menpo3d/pull/133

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
