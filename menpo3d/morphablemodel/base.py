from __future__ import annotations

from typing import Any, Generic, TypeVar, cast, Literal, overload, TYPE_CHECKING

import numpy as np

from menpo.base import name_of_callable, Copyable
from menpo.shape import ColouredTriMesh, TexturedTriMesh, PointCloud

from menpo3d.barycentric import barycentric_coordinate_interpolation
from menpo3d.base import MeshT

#: The kind of mesh a morphable model builds (ColouredTriMesh or TexturedTriMesh): only given back, so covariant
InstanceMeshT_co = TypeVar("InstanceMeshT_co", bound="TriMesh", covariant=True)

if TYPE_CHECKING:
    from collections.abc import Callable
    from menpo.image.base import Image
    from menpo.image.masked import MaskedImage
    from menpo.model.pca import PCAModel, PCAVectorModel
    from menpo.shape.mesh.base import TriMesh
    from numpy.typing import NDArray
    from menpo3d.morphablemodel.multilinear_model import MultilinearModel


class MorphableModel(Copyable, Generic[MeshT, InstanceMeshT_co]):
    r"""
    Abstract class for defining a Morphable Model.

    There are two subclasses, analogously to the :map:`TexturedTriMesh` and
    :map:`ColouredTriMesh`. The only differences come in two areas:

        1. How the shape and texture PCA models are combined in synthesising a
           new instance
        2. How the texture is sampled at locations in forming the cost
           function

    The vast majority of the code is shared in this superclass.

    Please see the references for a basic list of relevant papers.

    Parameters
    ----------
    shape_model : `menpo.model.PCAModel`
        The PCA model of the 3D shape. It is assumed that a shape instance is
        defined as a `menpo.shape.TriMesh`.
    texture_model : `menpo.model.PCAVectorModel`
        The PCA texture model. Note that the texture model can be feature
        based, in which case you need to specify the employed
        `holistic_features`.
    landmarks : `menpo.shape.PointUndirectedGraph`
        The set of sparse landmarks defined in the 3D space.
    holistic_features : `function`
        The features that were used for building the texture model. Please
        refer to `menpo.feature` for a list of potential features.
    diagonal : `int`
        This parameter was used to rescale the training images so that the
        diagonal of their bounding boxes matches the provided value. In other
        words, this parameter defined the size of the training images before
        extracting features.

    References
    ----------
    .. [1] V. Blanz, T. Vetter. "A morphable model for the synthesis of 3D
        faces", Conference on Computer Graphics and Interactive Techniques,
        pp. 187-194, 1999.
    .. [2] P. Paysan, R. Knothe, B. Amberg, S. Romdhani, T. Vetter. "A 3D
        face model for pose and illumination invariant face recognition",
        IEEE International Conference on Advanced Video and Signal Based
        Surveillance, pp. 296-301, 2009.
    """

    def __init__(
        self,
        shape_model: PCAModel[MeshT] | MultilinearModel[MeshT],
        texture_model: PCAModel | PCAVectorModel,
        landmarks: PointCloud,
        holistic_features: Callable[[Image], Image],
        diagonal: int | None,
    ) -> None:
        self.shape_model = shape_model
        self.texture_model = texture_model
        self.holistic_features = holistic_features
        self.diagonal = diagonal
        # Find mapping that brings landmarks in correspondence with shape model
        (
            self.model_landmarks_index,
            self.landmarks,
        ) = find_correspondences_between_shapes(
            landmarks, self._shape_mean(), return_pointcloud=True
        )

    def _shape_mean(self) -> MeshT:
        return self.shape_model.mean()

    def _shape_instance(self, weights: NDArray[Any] | list[float]) -> MeshT:
        return self.shape_model.instance(weights)

    @property
    def _shape_template(self) -> MeshT:
        return self.shape_model.template_instance

    @property
    def n_vertices(self) -> int:
        """
        Returns the number of vertices of the shape model's trimesh.

        :type: `int`
        """
        return self._shape_template.n_points

    @property
    def n_triangles(self) -> int:
        """
        Returns the number of triangles of the shape model's trimesh.

        :type: `int`
        """
        return self._shape_template.n_tris

    @property
    def _str_title(self) -> str:
        raise NotImplementedError

    @property
    def n_channels(self) -> int:
        raise NotImplementedError

    def _instance(
        self,
        shape_instance: TriMesh,
        texture_instance: Any,
        landmark_group: str,
    ) -> InstanceMeshT_co:
        # texture_instance is a vector or an image, depending on the subclass
        raise NotImplementedError

    def sample_texture_model(
        self, bcoords: NDArray[Any], tri_indices: NDArray[Any]
    ) -> NDArray[Any]:
        raise NotImplementedError

    def project_instance_on_texture_model(self, instance: Any) -> NDArray[Any]:
        # a ColouredTriMesh or a TexturedTriMesh, as the subclass builds
        raise NotImplementedError

    def instance(
        self,
        shape_weights: NDArray[Any] | list[float] | None = None,
        texture_weights: NDArray[Any] | list[float] | None = None,
        landmark_group: str = "landmarks",
    ) -> InstanceMeshT_co:
        r"""
        Generates a novel Morphable Model instance given a set of shape and
        texture weights. If no weights are provided, then the mean Morphable
        Model instance is returned.

        Note that the texture generated is always clipped to the range(0-1).

        Parameters
        ----------
        shape_weights : ``(n_weights,)`` `ndarray` or `list` or ``None``, optional
            The weights of the shape model that will be used to create a novel
            shape instance. If ``None``, the weights are assumed to be zero,
            thus the mean shape is used.
        texture_weights : ``(n_weights,)`` `ndarray` or `list` or ``None``, optional
            The weights of the texture model that will be used to create a
            novel texture instance. If ``None``, the weights are assumed
            to be zero, thus the mean appearance is used.
        landmark_group : `str`, optional
            The group name that will be used for the sparse landmarks that
            will be attached to the returned instance.

        Returns
        -------
        instance : `menpo.shape.ColouredTriMesh` or `menpo.shape.TexturedTriMesh`
            The instance: a coloured mesh for a :map:`ColouredMorphableModel`, a
            textured one for a :map:`TexturedMorphableModel`.
        """
        if shape_weights is None:
            shape_weights = np.zeros(self.shape_model.n_components)
        if texture_weights is None:
            texture_weights = np.zeros(self.texture_model.n_components)

        # Generate instance
        shape_instance = self._shape_instance(shape_weights)
        texture_instance = self.texture_model.instance(texture_weights)

        # Create and return trimesh
        return self._instance(shape_instance, texture_instance, landmark_group)

    def random_instance(
        self, landmark_group: str = "__landmarks__"
    ) -> InstanceMeshT_co:
        r"""
        Generates a random instance of the Morphable Model.

        Parameters
        ----------
        landmark_group : `str`, optional
            The group name that will be used for the sparse landmarks that
            will be attached to the returned instance. Default is
            ``'__landmarks__'``.

        Returns
        -------
        instance : `menpo.shape.ColouredTriMesh` or `menpo.shape.TexturedTriMesh`
            The instance: a coloured mesh for a :map:`ColouredMorphableModel`, a
            textured one for a :map:`TexturedMorphableModel`.
        """
        # TODO: this bit of logic should to be transferred down to PCAModel
        shape_weights = np.random.randn(self.shape_model.n_components)
        shape_instance = self._shape_instance(shape_weights)
        texture_weights = np.random.randn(self.texture_model.n_components)
        texture_instance = self.texture_model.instance(texture_weights)

        return self._instance(shape_instance, texture_instance, landmark_group)

    def __str__(self) -> str:
        cls_str = r"""{}
 - Shape model class: {}
   - {} vertices, {} triangles
   - {} shape components
   - Instance class: {}
 - Texture model class: {}
   - {} texture components
   - Diagonal of {} pixels
   - Features function is {}
   - {} channels
 - Sparse landmarks class: {}
   - {} landmarks
""".format(
            self._str_title,
            name_of_callable(self.shape_model),
            self.n_vertices,
            self.n_triangles,
            self.shape_model.n_components,
            name_of_callable(self._shape_template),
            name_of_callable(self.texture_model),
            self.texture_model.n_components,
            self.diagonal,
            name_of_callable(self.holistic_features),
            self.n_channels,
            name_of_callable(self.landmarks),
            self.landmarks.n_points,
        )
        return cls_str


class ColouredMorphableModel(MorphableModel[MeshT, ColouredTriMesh]):
    r"""
    A Morphable Model where the texture information is assigned as a per-vertex
    Color vector.

    Parameters
    ----------
    shape_model : `menpo.model.PCAModel`
        The PCA model of the 3D shape. It is assumed that a shape instance is
        defined as a `menpo.shape.TriMesh`.
    texture_model : `menpo.model.PCAVectorModel`
        The PCA model of the per-vertex texture. It is assumed that a texture
        instance is defined as an ``(n_vertices * n_channels,)`` vector,
        where `n_vertices` should be the same as in the case of the
        `shape_model`. Note that the texture model can be feature based, in
        which case you need to specify the employed `holistic_features`.
    landmarks : `menpo.shape.PointUndirectedGraph`
        The set of sparse landmarks defined in the 3D space.
    holistic_features : `function`
        The features that were used for building the texture model. Please
        refer to `menpo.feature` for a list of potential features.
    diagonal : `int`
        This parameter was used to rescale the training images so that the
        diagonal of their bounding boxes matches the provided value. In other
        words, this parameter defined the size of the training images before
        extracting features.

    References
    ----------
    .. [1] V. Blanz, T. Vetter. "A morphable model for the synthesis of 3D
        faces", Conference on Computer Graphics and Interactive Techniques,
        pp. 187-194, 1999.
    .. [2] P. Paysan, R. Knothe, B. Amberg, S. Romdhani, T. Vetter. "A 3D
        face model for pose and illumination invariant face recognition",
        IEEE International Conference on Advanced Video and Signal Based
        Surveillance, pp. 296-301, 2009.
    """

    # a model of vectors
    texture_model: PCAVectorModel

    @property
    def _str_title(self) -> str:
        return "Coloured Morphable Model"

    @property
    def n_channels(self) -> int:
        """
        Returns the number of channels of the texture model.

        :type: `int`
        """
        return int(self.texture_model.n_features / self.n_vertices)

    def _instance(
        self,
        shape_instance: TriMesh,
        texture_instance: NDArray[Any],
        landmark_group: str,
    ) -> ColouredTriMesh:
        # Reshape the texture instance
        texture_instance = texture_instance.reshape([-1, self.n_channels])

        # restrict the texture to 0-1
        # texture_instance = np.clip(texture_instance, 0, 1)

        # Create trimesh
        trimesh = ColouredTriMesh(
            shape_instance.points,
            trilist=shape_instance.trilist,
            colours=texture_instance,
        )
        # Attach landmarks to trimesh
        trimesh.landmarks[landmark_group] = self.landmarks
        # Return trimesh
        return trimesh

    def sample_texture_model(
        self, bcoords: NDArray[Any], tri_indices: NDArray[Any]
    ) -> NDArray[Any]:
        shape_template = self._shape_template
        vertex_indices = shape_template.trilist[tri_indices]

        t_model = self.texture_model.components.reshape(
            [self.texture_model.n_components, -1, self.n_channels]
        )
        # n: components    s: samples    t: triangle    c: channels
        return np.einsum("nstc, st -> scn", t_model[:, vertex_indices], bcoords)

    def project_instance_on_texture_model(
        self, instance: ColouredTriMesh
    ) -> NDArray[Any]:
        return self.texture_model.project(instance.colours.ravel())


class TexturedMorphableModel(MorphableModel[MeshT, TexturedTriMesh]):
    r"""
    A Morphable Model where the texture information is assigned as image, with
    texture coordinates linking the vertex locations to the texture. This allows
    for a Model with differing spatial and texture resolutions.

    Parameters
    ----------
    shape_model : `menpo.model.PCAModel`
        The PCA model of the 3D shape. It is assumed that a shape instance is
        defined as a :map:`TriMesh`.
    texture_model : :map:`PCAModel`.
        The PCA model of texture. It is assumed that a texture instance is
        defined as a `menpo.image.Image`. Note that the texture model can be
        feature based, in which case you need to specify the employed
        `holistic_features`.
    landmarks : `menpo.shape.PointUndirectedGraph`
        The set of sparse landmarks defined in the 3D space.
    tcoords : `menpo.shape.PointCloud`
        The texture coordinates linking any instance of the `texture_model`
        to any instance of the `shape_model`.
    holistic_features : `function`
        The features that were used for building the texture model. Please
        refer to `menpo.feature` for a list of potential features.
    diagonal : `int`
        This parameter was used to rescale the training images so that the
        diagonal of their bounding boxes matches the provided value. In other
        words, this parameter defined the size of the training images before
        extracting features.
    """

    # a model of images
    texture_model: PCAModel[Image]

    def __init__(
        self,
        shape_model: PCAModel[MeshT] | MultilinearModel[MeshT],
        texture_model: PCAModel[Image],
        landmarks: PointCloud,
        tcoords: PointCloud,
        holistic_features: Callable[[Image], Image],
        diagonal: int | None,
    ) -> None:
        super(TexturedMorphableModel, self).__init__(
            shape_model, texture_model, landmarks, holistic_features, diagonal
        )
        self.tcoords = tcoords
        self.tcoords_pixel_scaled = self.instance().tcoords_pixel_scaled()

    @property
    def _str_title(self) -> str:
        return "Textured Morphable Model"

    @property
    def n_channels(self) -> int:
        """
        Returns the number of channels of the texture model.

        :type: `int`
        """
        return self.texture_model.template_instance.n_channels

    def _instance(
        self,
        shape_instance: TriMesh,
        texture_instance: Image,
        landmark_group: str,
    ) -> TexturedTriMesh:
        # Create trimesh

        # restrict the texture to 0-1
        # texture_instance.pixels = np.clip(texture_instance.pixels, 0, 1)

        trimesh = TexturedTriMesh(
            shape_instance.points,
            trilist=shape_instance.trilist,
            tcoords=self.tcoords.points,
            texture=texture_instance,
        )
        # Attach landmarks to trimesh
        trimesh.landmarks[landmark_group] = self.landmarks
        # Return trimesh
        return trimesh

    def sample_texture_model(
        self, bcoords: NDArray[Any], tri_indices: NDArray[Any]
    ) -> NDArray[Any]:
        shape_template = self._shape_template
        texture_template = self.texture_model.template_instance

        sample_points_in_texture = barycentric_coordinate_interpolation(
            shape_template, self.tcoords_pixel_scaled.points, bcoords, tri_indices
        )

        to_index = sample_points_in_texture.round().astype(int)

        texture_index_img = texture_template.from_vector(
            np.arange(self.texture_model.n_features)
        )

        # TODO shouldn't get out of mask samples here, but we do (hence
        # unmasked). This means for some samples every time in UV space
        # we are getting the wrong point.
        # the textures are masked images
        pca_sample_locations = (
            cast("MaskedImage", texture_index_img)
            .as_unmasked()
            .sample(to_index, order=0)
        )

        x = self.texture_model.components[:, pca_sample_locations]
        return np.swapaxes(x, 0, 2)

    def project_instance_on_texture_model(
        self, instance: TexturedTriMesh
    ) -> NDArray[Any]:
        return self.texture_model.project(instance.texture)


@overload
def find_correspondences_between_shapes(
    source: PointCloud, target: PointCloud, return_pointcloud: Literal[True] = ...
) -> tuple[NDArray[Any], PointCloud]: ...


@overload
def find_correspondences_between_shapes(
    source: PointCloud, target: PointCloud, return_pointcloud: Literal[False]
) -> NDArray[Any]: ...


def find_correspondences_between_shapes(
    source: PointCloud, target: PointCloud, return_pointcloud: bool = True
) -> tuple[NDArray[Any], PointCloud] | NDArray[Any]:
    """
    It maps the landmarks in the source pointcloud to their corresponding
    indices in the target pointcloud. It optionally returns the source
    pointcloud with landmarks in correspondence to the target pointcloud.

    Parameters
    ----------
    source : `menpo.shape.PointCloud`
        The source pointcloud.
    target : `menpo.shape.PointCloud`
        The target pointcloud.
    return_pointcloud : `bool`, optional
        If ``True``, then the source pointcloud with landmarks in correspondence
        to the target pointcloud. It is returned only
        if ``return_pointcloud == True``.

    Returns
    -------
    map_source_to_target : ``(source_n_points,)`` `ndarray`
        The mapping between the points of source and target.
    source_in_correspondence : `menpo.shape.PointCloud`
        The source pointcloud with landmarks in correspondence will also be
        returned.
    """
    # Compute distance between source and target landmarks
    distances = source.distance_to(target)

    # Map source landmarks to target landmarks
    map_source_to_target = np.argmin(distances, 1)

    # Create pointcloud with source landmarks that are in correspondence
    # with target
    if return_pointcloud:
        return map_source_to_target, PointCloud(target.points[map_source_to_target, :])
    else:
        return map_source_to_target
