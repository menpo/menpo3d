from __future__ import annotations

from typing import Any, Literal, TYPE_CHECKING, cast, overload

import warnings
from functools import partial

from menpo.base import partial_doc
from menpo.io.input.base import (
    glob_with_suffix,
    _import_glob_lazy_list,
    _import,
    _import_object_attach_landmarks,
    _data_dir_path,
    _data_path_to,
    _ls_builtin_assets,
    BuiltinAssets,
    _import_builtin_asset,
    _register_importer,
)
from menpo.io.input import image_paths
from menpo.io.input.base import merge_all_dicts
from menpo3d.base import menpo3d_src_dir_path
from .extensions import mesh_types, mesh_landmark_types, lsfm_types

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from pathlib import Path
    from menpo.base import LazyList
    from menpo.io.types import ImageLandmarkResolver
    from menpo.model.pca import PCAModel
    from menpo.shape import PointCloud, TriMesh


def mesh_paths(pattern: Path | str) -> Iterator[Path]:
    r"""
    Return mesh filepaths that Menpo3d can import that match the glob pattern.
    """
    return glob_with_suffix(pattern, mesh_types)


def landmark_file_paths(pattern: Path | str) -> Iterator[Path]:
    r"""
    Return landmark file filepaths that Menpo3d can import that match the glob
    pattern.
    """
    return glob_with_suffix(pattern, mesh_landmark_types)


def same_name_texture(
    path: Path, paths_callable: Callable[..., Iterable[Path]] = image_paths
) -> Path | None:
    r"""
    Default image texture resolver. Returns **the lexicographically
    sorted first** texture found to have the same stem as the asset. A warning
    is raised if more than one texture is found.
    """
    # pattern finding all landmarks with the same stem
    pattern = path.with_suffix(".*")
    texture_paths = sorted(paths_callable(pattern))
    if len(texture_paths) > 1:
        warnings.warn("More than one texture found for file, returning only the first.")
    if not texture_paths:
        return None
    return texture_paths[0]


def same_name_landmark(
    path: Path, paths_callable: Callable[..., Iterable[Path]] = landmark_file_paths
) -> dict[str, Any]:
    r"""
    Default mesh landmark resolver. Returns all the landmarks (in the files of
    the mesh landmark types: ``.pts3``, ``.lm3``, ``.lan``, ``.bnd``,
    ``.ljson``) found to have the same stem as the asset.

    It is menpo's ``same_name`` with menpo3d's landmark importers: menpo's reads
    the files it finds with the importers of image landmarks, which raised for
    every mesh landmark type but ``.ljson``.
    """
    pattern = path.with_suffix(".*")
    groups = []
    for p in paths_callable(pattern):
        landmarks = import_landmark_file(p)
        # the .lm3, .lan and .bnd importers give one group, not a dict of them: name it after its type
        groups.append(
            landmarks
            if isinstance(landmarks, dict)
            else {p.suffix[1:].upper(): landmarks}
        )
    return merge_all_dicts(groups)


menpo3d_data_dir_path = partial_doc(_data_dir_path, menpo3d_src_dir_path)

menpo3d_ls_builtin_assets = partial_doc(_ls_builtin_assets, menpo3d_data_dir_path)

menpo3d_data_path_to = partial_doc(
    _data_path_to, menpo3d_data_dir_path, menpo3d_ls_builtin_assets
)

_menpo3d_import_builtin_asset = partial_doc(
    _import_builtin_asset,
    menpo3d_data_path_to,
    mesh_types,
    mesh_landmark_types,
    texture_resolver=same_name_texture,
)


register_mesh_importer = partial_doc(_register_importer, mesh_types)
register_landmark_importer = partial_doc(_register_importer, mesh_landmark_types)


def import_mesh(
    filepath: Path | str,
    landmark_resolver: ImageLandmarkResolver | None = same_name_landmark,
    texture_resolver: Callable[[Path], Path | None] | None = same_name_texture,
) -> TriMesh:
    r"""Single mesh (and associated landmarks and texture) importer.

    Iff an mesh file is found at `filepath`, returns a :map:`TriMesh`
    representing it. Landmark files sharing the same filename
    will be imported and attached too. If texture coordinates and a suitable
    texture are found the object returned will be a :map:`TexturedTriMesh`.

    Parameters
    ----------
    filepath : `str`
        A relative or absolute filepath to an image file.
    landmark_resolver : `function`, optional
        This function will be used to find landmarks for the
        mesh. The function should take one argument (the mesh itself) and
        return a dictionary of the form ``{'group_name': 'landmark_filepath'}``
        Default finds landmarks with the same name as the mesh file.
    texture : `bool`, optional
        If ``False``, don't search for textures.

    Returns
    -------
    trimesh : :map:`TriMesh`
        An instantiated :map:`TriMesh` (or subclass thereof)
    """
    kwargs = {"texture_resolver": texture_resolver}
    # the importers of mesh_types all return a TriMesh (or subclass)
    return cast(
        "TriMesh",
        _import(
            filepath,
            mesh_types,
            landmark_resolver=landmark_resolver,
            landmark_ext_map=mesh_landmark_types,
            landmark_attach_func=_import_object_attach_landmarks,
            importer_kwargs=kwargs,
        ),
    )


@overload
def import_meshes(
    pattern: Path | str,
    max_meshes: int | None = None,
    shuffle: bool = False,
    landmark_resolver: ImageLandmarkResolver | None = same_name_landmark,
    textures: bool = True,
    as_generator: Literal[False] = False,
    verbose: bool = False,
) -> LazyList[TriMesh]: ...
@overload
def import_meshes(
    pattern: Path | str,
    max_meshes: int | None = None,
    shuffle: bool = False,
    landmark_resolver: ImageLandmarkResolver | None = same_name_landmark,
    textures: bool = True,
    *,
    as_generator: Literal[True],
    verbose: bool = False,
) -> Iterator[TriMesh]: ...
@overload
def import_meshes(
    pattern: Path | str,
    max_meshes: int | None = None,
    shuffle: bool = False,
    landmark_resolver: ImageLandmarkResolver | None = same_name_landmark,
    textures: bool = True,
    as_generator: bool = False,
    verbose: bool = False,
) -> LazyList[TriMesh] | Iterator[TriMesh]: ...
def import_meshes(
    pattern: Path | str,
    max_meshes: int | None = None,
    shuffle: bool = False,
    landmark_resolver: ImageLandmarkResolver | None = same_name_landmark,
    textures: bool = True,
    as_generator: bool = False,
    verbose: bool = False,
) -> LazyList[TriMesh] | Iterator[TriMesh]:
    r"""Multiple mesh importer.

    Makes it's best effort to import and attach relevant related
    information such as landmarks. It searches the directory for files that
    begin with the same filename and end in a supported extension.

    If texture coordinates and a suitable texture are found the object
    returned will be a :map:`TexturedTriMesh`.

    Note that this is a function returns a :map:`LazyList`. Therefore, the
    function will return immediately and indexing into the returned list
    will load the landmarks at run time. If all meshes should be loaded, then
    simply wrap the returned :map:`LazyList` in a Python `list`.

    Parameters
    ----------
    pattern : `str`
        The glob path pattern to search for textures and meshes.
    max_meshes : positive `int`, optional
        If not ``None``, only import the first ``max_meshes`` meshes found.
        Else, import all.
    shuffle : `bool`, optional
        If ``True``, the order of the returned meshes will be randomised. If
        ``False``, the order of the returned meshes will be alphanumerically
        ordered.
    landmark_resolver : `function`, optional
        This function will be used to find landmarks for the
        mesh. The function should take one argument (the mesh itself) and
        return a dictionary of the form ``{'group_name': 'landmark_filepath'}``
        Default finds landmarks with the same name as the mesh file.
    textures : `bool`, optional
        If ``False``, don't search for textures.
    as_generator : `bool`, optional
        If ``True``, the function returns a generator and assets will be yielded
        one after another when the generator is iterated over.
    verbose : `bool`, optional
        If ``True`` progress of the importing will be dynamically reported.

    Returns
    -------
    lazy_list : :map:`LazyList` or generator of Python objects
        A :map:`LazyList` or generator yielding Python objects inside the
        pickle files found to match the glob pattern provided.

    Raises
    ------
    ValueError
        If no meshes are found at the provided glob.
    """
    kwargs = {"texture_resolver": same_name_texture if textures else None}
    return _import_glob_lazy_list(
        pattern,
        mesh_types,
        max_assets=max_meshes,
        shuffle=shuffle,
        landmark_resolver=landmark_resolver,
        landmark_ext_map=mesh_landmark_types,
        importer_kwargs=kwargs,
        as_generator=as_generator,
        landmark_attach_func=_import_object_attach_landmarks,
        verbose=verbose,
    )


def import_landmark_file(
    filepath: Path | str,
    landmark_resolver: ImageLandmarkResolver | None = same_name_landmark,
) -> dict[str, PointCloud]:
    r"""Single landmark group importer.

    Iff an landmark file is found at `filepath`, returns a :map:`LandmarkGroup`
    representing it.

    Parameters
    ----------
    filepath : `str`
        A relative or absolute filepath to an landmark file.

    Returns
    -------
    :map:`LandmarkGroup`
        The :map:`LandmarkGroup` that the file format represents.

    """
    # the importers of mesh_landmark_types return the landmark groups of the file
    return cast(
        "dict[str, PointCloud]",
        _import(filepath, mesh_landmark_types, landmark_resolver=landmark_resolver),
    )


@overload
def import_landmark_files(
    pattern: Path | str,
    max_landmarks: int | None = None,
    shuffle: bool = False,
    as_generator: Literal[False] = False,
    verbose: bool = False,
) -> LazyList[dict[str, PointCloud]]: ...
@overload
def import_landmark_files(
    pattern: Path | str,
    max_landmarks: int | None = None,
    shuffle: bool = False,
    *,
    as_generator: Literal[True],
    verbose: bool = False,
) -> Iterator[dict[str, PointCloud]]: ...
@overload
def import_landmark_files(
    pattern: Path | str,
    max_landmarks: int | None = None,
    shuffle: bool = False,
    as_generator: bool = False,
    verbose: bool = False,
) -> LazyList[dict[str, PointCloud]] | Iterator[dict[str, PointCloud]]: ...
def import_landmark_files(
    pattern: Path | str,
    max_landmarks: int | None = None,
    shuffle: bool = False,
    as_generator: bool = False,
    verbose: bool = False,
) -> LazyList[dict[str, PointCloud]] | Iterator[dict[str, PointCloud]]:
    r"""Multiple landmark file importer.

    Note that this is a function returns a :map:`LazyList`. Therefore, the
    function will return immediately and indexing into the returned list
    will load the landmarks at run time. If all landmarks should be loaded, then
    simply wrap the returned :map:`LazyList` in a Python `list`.

    Parameters
    ----------
    pattern : `str`
        The glob path pattern to search for landmarks.
    max_landmarks : positive `int`, optional
        If not ``None``, only import the first ``max_landmarks`` found.
        Else, import all.
    shuffle : `bool`, optional
        If ``True``, the order of the returned landmark files will be
        randomised. If ``False``, the order of the returned landmark files will
        be alphanumerically ordered.
    as_generator : `bool`, optional
        If ``True``, the function returns a generator and assets will be yielded
        one after another when the generator is iterated over.
    verbose : `bool`, optional
        If ``True`` progress of the importing will be dynamically reported.

    Returns
    ------
    lazy_list : :map:`LazyList` or generator of Python objects
        A :map:`LazyList` or generator yielding Python objects inside the
        pickle files found to match the glob pattern provided.

    Raises
    ------
    ValueError
        If no landmarks are found at the provided glob.

    """
    return _import_glob_lazy_list(
        pattern,
        mesh_landmark_types,
        max_assets=max_landmarks,
        shuffle=shuffle,
        as_generator=as_generator,
        verbose=verbose,
    )


def import_lsfm_model(filepath: Path | str) -> PCAModel[TriMesh]:
    r"""Import a LSFM Morphable Model


    Parameters
    ----------
    filepath : `str`
        A relative or absolute filepath to a LSFM model mat file.

    Returns
    -------
    :map:`PCAModel`
        The 3DMM contained in the LSFM mat file.

    """
    # lsfm_model_importer returns the PCAModel of the file
    return cast(
        "PCAModel[TriMesh]", _import(filepath, lsfm_types, landmark_resolver=None)
    )


import_builtin_asset = BuiltinAssets(_menpo3d_import_builtin_asset)

for asset in menpo3d_ls_builtin_assets():
    setattr(
        import_builtin_asset,
        asset.replace(".", "_"),
        partial(_menpo3d_import_builtin_asset, asset),
    )
