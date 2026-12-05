from __future__ import annotations

from typing import Any, TypeVar, cast, overload, TYPE_CHECKING

import copy

import numpy as np

from menpo.model import PCAModel
from menpo.transform import AlignmentAffine, AlignmentSimilarity, Rotation
from menpo.shape import PointCloud

import menpo3d.checks as checks
from menpo3d.camera import PerspectiveCamera, OrthographicCamera

from .algorithm import SimultaneousForwardAdditive
from .result import MMAlgorithmResult, MMResult
from .shapemodel import ShapeModel

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from menpo.model.pca import PCAVectorModel
    from menpo.image.base import Image
    from menpo.shape.mesh.base import TriMesh
    from menpo.shape.pointcloud import PointCloud
    from menpo.transform.homogeneous.affine import Affine
    from numpy.typing import NDArray
    from menpo3d.morphablemodel.algorithm.lk import LucasKanade
    from menpo3d.morphablemodel.base import MorphableModel
    from menpo3d.morphablemodel.multilinear_model import MultilinearModel
    from .algorithm.lk import MMMesh


class MMFitter(object):
    r"""
    Abstract class for defining a multi-scale Morphable Model fitter.

    Parameters
    ----------
    mm : :map:`ColouredMorphableModel` or :map:`TexturedMorphableModel`
        The trained Morphable Model.
    algorithms : `list` of `class`
        The list of algorithm objects that will perform the fitting per scale.
    camera_cls : `menpo3d.camera.PerspectiveCamera` or `menpo3d.camera.OrthographicCamera`
        The camera class to use.
    """

    def __init__(
        self,
        mm: MorphableModel[Any, MMMesh],
        algorithms: Sequence[LucasKanade],
        camera_cls: type[OrthographicCamera],
    ) -> None:
        # Assign model and algorithms
        self._model = mm
        self.algorithms = algorithms
        self.n_scales = len(self.algorithms)
        self.camera_cls = camera_cls

    @property
    def mm(self) -> MorphableModel[Any, MMMesh]:
        r"""
        The trained Morphable Model.

        :type: :map:`ColouredMorphableModel` or `:map:`TexturedMorphableModel`
        """
        return self._model

    @property
    def holistic_features(self) -> Callable[[Image], Image]:
        r"""
        The features that are extracted from the input image.

        :type: `function`
        """
        return self.mm.holistic_features

    @property
    def diagonal(self) -> int | None:
        r"""
        The diagonal used to rescale the image.

        :type: `int`
        """
        return self.mm.diagonal

    def _prepare_image(
        self, image: Image, initial_shape: PointCloud
    ) -> tuple[Image, PointCloud, Affine]:
        r"""
        Function the performs pre-processing on the image to be fitted. This
        involves the following steps:

            1. Rescale image so that the provided initial_shape has the
               specified diagonal.
            2. Compute features
            3. Estimate the affine transform introduced by the rescale to
               diagonal and features extraction

        Parameters
        ----------
        image : `menpo.image.Image` or subclass
            The image to be fitted.
        initial_shape : `menpo.shape.PointCloud`
            The initial shape estimate from which the fitting procedure
            will start.

        Returns
        -------
        image : `menpo.image.Image`
            The feature-based image.
        initial_shape : `menpo.shape.PointCloud`
            The rescaled initial shape.
        affine_transform : `menpo.transform.Affine`
            The affine transform that is the inverse of the transformations
            introduced by the rescale wrt diagonal as well as the feature
            extraction.
        """
        # Attach landmarks to the image, in order to make transforms easier
        image.landmarks["__initial_shape"] = initial_shape

        if self.diagonal is not None:
            # Rescale image so that initial_shape matches the provided diagonal
            tmp_image = image.rescale_landmarks_to_diagonal_range(
                self.diagonal, group="__initial_shape"
            )
        else:
            tmp_image = image
        # Extract features
        feature_image = self.holistic_features(tmp_image)

        # Get final transformed landmarks
        new_initial_shape = feature_image.landmarks["__initial_shape"]

        # Now we have introduced an affine transform that consists of the image
        # rescaled based on the diagonal, as well as potential rescale
        # (down-sampling) caused by features. We need to store this transform
        # (estimated by AlignmentAffine) in order to be able to revert it at
        # the final fitting result.
        affine_transform = AlignmentAffine(new_initial_shape, initial_shape)

        # Detach added landmarks from image
        del image.landmarks["__initial_shape"]

        return feature_image, new_initial_shape, affine_transform

    def _align_mean_shape_with_bbox(self, bbox: PointCloud) -> PointCloud:
        # Convert 3D landmarks to 2D by removing the Z axis
        template_shape = PointCloud(self.mm.landmarks.points[:, [1, 0]])

        # Rotation that flips over x axis
        rot_matrix = np.eye(template_shape.n_dims)
        rot_matrix[0, 0] = -1
        template_shape = Rotation(rot_matrix, skip_checks=True).apply(template_shape)

        # Align the 2D landmarks' bbox with the provided bbox
        return AlignmentSimilarity(template_shape.bounding_box(), bbox).apply(
            template_shape
        )

    def _fit(
        self,
        image: Image,
        camera: OrthographicCamera,
        instance: MMMesh | None = None,
        gt_mesh: TriMesh | None = None,
        max_iters: int | list[int] = 50,
        camera_update: bool = False,
        focal_length_update: bool = False,
        reconstruction_weight: float | None = 1.0,
        shape_prior_weight: float | None = None,
        texture_prior_weight: float | None = None,
        landmarks_prior_weight: float | None = None,
        landmarks: PointCloud | None = None,
        return_costs: bool = False,
    ) -> list[MMAlgorithmResult]:
        # Check provided instance
        if instance is None:
            instance = self.mm.instance()

        # Check arguments
        max_iters_per_scale = checks.check_max_iters(max_iters, self.n_scales)
        reconstruction_weights = checks.check_multi_scale_param(
            self.n_scales,
            (float, int, None),
            "reconstruction_prior_weight",
            reconstruction_weight,
        )
        shape_prior_weights = checks.check_multi_scale_param(
            self.n_scales, (float, int, None), "shape_prior_weight", shape_prior_weight
        )
        texture_prior_weights = checks.check_multi_scale_param(
            self.n_scales,
            (float, int, None),
            "texture_prior_weight",
            texture_prior_weight,
        )
        landmarks_prior_weights = checks.check_multi_scale_param(
            self.n_scales,
            (float, int, None),
            "landmarks_prior_weight",
            landmarks_prior_weight,
        )
        for i in range(self.n_scales):
            if reconstruction_weights[i] is None and landmarks_prior_weights[i] is None:
                reconstruction_weights[i] = 1.0
            if reconstruction_weights[i] is None:
                texture_prior_weights[i] = None

        # Initialize list of algorithm results
        algorithm_results: list[MMAlgorithmResult] = []

        # Main loop at each scale level
        for i in range(self.n_scales):
            # Run algorithm
            algorithm_result = self.algorithms[i].run(
                image,
                instance,
                camera,
                gt_mesh=gt_mesh,
                max_iters=max_iters_per_scale[i],
                camera_update=camera_update,
                focal_length_update=focal_length_update,
                reconstruction_weight=reconstruction_weights[i],
                shape_prior_weight=shape_prior_weights[i],
                texture_prior_weight=texture_prior_weights[i],
                landmarks_prior_weight=landmarks_prior_weights[i],
                landmarks=landmarks,
                return_costs=return_costs,
            )

            # Get current instance
            instance = cast(
                "MMMesh", algorithm_result.final_mesh
            )  # a mesh of the model
            camera = algorithm_result.final_camera_transform

            # Add algorithm result to the list
            algorithm_results.append(algorithm_result)

        return algorithm_results

    def fit_from_camera(
        self,
        image: Image,
        camera: OrthographicCamera,
        instance: MMMesh | None = None,
        gt_mesh: TriMesh | None = None,
        max_iters: int | list[int] = 50,
        camera_update: bool = False,
        focal_length_update: bool = False,
        shape_prior_weight: float | None = 1.0,
        texture_prior_weight: float | None = 1.0,
        return_costs: bool = False,
    ) -> MMResult:
        # Execute multi-scale fitting
        algorithm_results = self._fit(
            image,
            camera,
            instance=instance,
            gt_mesh=gt_mesh,
            max_iters=max_iters,
            camera_update=camera_update,
            focal_length_update=focal_length_update,
            reconstruction_weight=1.0,
            shape_prior_weight=shape_prior_weight,
            texture_prior_weight=texture_prior_weight,
            landmarks_prior_weight=None,
            landmarks=None,
            return_costs=return_costs,
        )

        # Return multi-scale fitting result
        return self._fitter_result(
            image=image,
            algorithm_results=algorithm_results,
            affine_transform=Rotation.init_identity(n_dims=2),
            gt_mesh=gt_mesh,
        )

    def fit_from_bb(
        self,
        image: Image,
        initial_bb: PointCloud,
        gt_mesh: TriMesh | None = None,
        max_iters: int | list[int] = 50,
        camera_update: bool = False,
        focal_length_update: bool = False,
        reconstruction_weight: float | None = 1.0,
        shape_prior_weight: float | None = 1.0,
        texture_prior_weight: float | None = 1.0,
        return_costs: bool = False,
        distortion_coeffs: NDArray[Any] | None = None,
    ) -> MMResult:
        initial_shape = self._align_mean_shape_with_bbox(initial_bb)
        return self.fit_from_shape(
            image=image,
            initial_shape=initial_shape,
            gt_mesh=gt_mesh,
            max_iters=max_iters,
            camera_update=camera_update,
            focal_length_update=focal_length_update,
            reconstruction_weight=reconstruction_weight,
            shape_prior_weight=shape_prior_weight,
            texture_prior_weight=texture_prior_weight,
            landmarks_prior_weight=None,
            return_costs=return_costs,
            distortion_coeffs=distortion_coeffs,
            init_shape_params_from_lms=False,
        )

    def fit_from_shape(
        self,
        image: Image,
        initial_shape: PointCloud,
        gt_mesh: TriMesh | None = None,
        max_iters: int | list[int] = 50,
        camera_update: bool = True,
        focal_length_update: bool = False,
        reconstruction_weight: float | None = 1.0,
        shape_prior_weight: float | None = 1.0,
        texture_prior_weight: float | None = 1.0,
        landmarks_prior_weight: float | None = 1.0,
        return_costs: bool = False,
        distortion_coeffs: NDArray[Any] | None = None,
        init_shape_params_from_lms: bool = False,
    ) -> MMResult:
        # Check that the provided initial shape has the same number of points
        # as the landmarks of the model
        if initial_shape.n_points != self.mm.landmarks.n_points:
            raise ValueError(
                "The provided 2D initial shape must have {} landmark points.".format(
                    self.mm.landmarks.n_points
                )
            )

        # Rescale image and extract features
        rescaled_image, rescaled_initial_shape, affine_transform = self._prepare_image(
            image, initial_shape
        )

        # Estimate view, projection and rotation transforms from the
        # provided initial shape
        camera = self.camera_cls.init_from_2d_projected_shape(
            self.mm.landmarks,
            rescaled_initial_shape,
            rescaled_image.shape,
            distortion_coeffs=distortion_coeffs,
        )

        if init_shape_params_from_lms:
            # Wrap the shape model in a container that allows us to mask the
            # PCA basis spatially
            shape_model = self.mm.shape_model
            if not isinstance(shape_model, PCAModel):
                # ShapeModel masks the components of one PCA model
                raise ValueError(
                    "init_shape_params_from_lms needs a morphable model whose shape model is a PCAModel, not a "
                    f"{type(shape_model).__name__}"
                )
            sm = ShapeModel(shape_model)
            # Only keep the landmark points in the basis
            sm_lms_3d = sm.mask_points(self.mm.model_landmarks_index)

            # Warp the basis with the camera and retain only the first two dims
            sm_lms_2d = camera.apply(sm_lms_3d).mask_dims([0, 1])
            # Project onto the first few shape components to give an initial
            # shape
            shape_weights = sm_lms_2d.project(rescaled_initial_shape, n_components=10)
            instance = self.mm.instance(shape_weights)
        else:
            instance = None

        # Execute multi-scale fitting
        algorithm_results = self._fit(
            rescaled_image,
            camera,
            instance=instance,
            gt_mesh=gt_mesh,
            max_iters=max_iters,
            camera_update=camera_update,
            focal_length_update=focal_length_update,
            reconstruction_weight=reconstruction_weight,
            shape_prior_weight=shape_prior_weight,
            texture_prior_weight=texture_prior_weight,
            landmarks_prior_weight=landmarks_prior_weight,
            landmarks=rescaled_initial_shape,
            return_costs=return_costs,
        )

        # Return multi-scale fitting result
        return self._fitter_result(
            image=image,
            algorithm_results=algorithm_results,
            affine_transform=affine_transform,
            gt_mesh=gt_mesh,
        )

    def _fitter_result(
        self,
        image: Image,
        algorithm_results: Sequence[MMAlgorithmResult],
        affine_transform: Affine,
        gt_mesh: TriMesh | None = None,
    ) -> MMResult:
        return MMResult(
            algorithm_results,
            [affine_transform] * self.n_scales,
            self.n_scales,
            image=image,
            gt_mesh=gt_mesh,
            model_landmarks_index=self.mm.model_landmarks_index,
        )


class LucasKanadeMMFitter(MMFitter):
    def __init__(
        self,
        mm: MorphableModel[Any, MMMesh],
        lk_algorithm_cls: type[LucasKanade] = SimultaneousForwardAdditive,
        n_scales: int = 1,
        n_shape: int | float | list[int | float] = 1.0,
        n_texture: int | float | list[int | float] = 1.0,
        n_samples: int | list[int] = 1000,
        camera_cls: type[OrthographicCamera] = PerspectiveCamera,
    ) -> None:
        # Check parameters
        n_shapes = checks.check_multi_scale_param(n_scales, (int,), "n_shape", n_shape)
        n_textures = checks.check_multi_scale_param(
            n_scales, (int,), "n_texture", n_texture
        )
        self.n_samples = checks.check_multi_scale_param(
            n_scales, (int,), "n_samples", n_samples
        )
        if camera_cls in [PerspectiveCamera, OrthographicCamera]:
            self.camera_cls = camera_cls
        else:
            raise ValueError(
                "Camera can be either PerspectiveCamera orOrthographicCamera"
            )

        # Create list of algorithms
        algorithms = []
        for i in range(n_scales):
            # each scale works on its own trimmed copy (it shares the memory of
            # the models of mm, which it leaves as they are)
            mm_scale = trimmed_copy(mm, n_shape=n_shapes[i], n_texture=n_textures[i])
            algorithms.append(lk_algorithm_cls(mm_scale, self.n_samples[i]))

        # Call superclass
        super(LucasKanadeMMFitter, self).__init__(
            mm=mm, algorithms=algorithms, camera_cls=camera_cls
        )

    def __str__(self) -> str:
        scales_lines = []
        lvl_str_tmplt = r"""   - Scale {}
     - {} active shape components
     - {} active texture components"""
        for k in range(self.n_scales):
            scales_lines.append(
                lvl_str_tmplt.format(
                    k,
                    self.algorithms[k].model.shape_model.n_components,
                    self.algorithms[k].model.texture_model.n_components,
                )
            )
        scales_info = "\n".join(scales_lines)

        cls_str = r"""{class_title}
 - {scales} scales
{scales_info}
    """.format(
            class_title=self.algorithms[0].__str__(),
            scales=self.n_scales,
            scales_info=scales_info,
        )
        return self.mm.__str__() + cls_str


_MM = TypeVar("_MM", bound="MorphableModel[Any, Any]")


def trimmed_copy(
    mm: _MM,
    n_shape: int | float | None = None,
    n_texture: int | float | None = None,
) -> _MM:
    r"""
    Returns a copy of a morphable model whose shape and texture models are
    trimmed to ``n_shape`` and ``n_texture`` components: they share the
    memory of the models of ``mm`` (see `menpo.model.PCAVectorModel.trim_components`),
    so nothing large is copied, and ``mm`` is left as it is.

    Parameters
    ----------
    mm : :map:`MorphableModel`
        The morphable model.
    n_shape, n_texture : `int` or `float` or ``None``
        The number of components to keep (a `float` is the ratio of the
        variance to keep). ``None`` keeps all of them.

    Returns
    -------
    mm : `type(mm)`
        The copy.

    Raises
    ------
    ValueError
        n_components can be an integer or a float or None
    """
    new = copy.copy(mm)
    new.shape_model = _trimmed(mm.shape_model, n_shape)
    new.texture_model = _trimmed(mm.texture_model, n_texture)
    return new


_T = TypeVar("_T", bound=PointCloud)
_V = TypeVar("_V")


@overload
def _trimmed(
    model: MultilinearModel[_T], n_components: str | float | None
) -> MultilinearModel[_T]: ...


@overload
def _trimmed(model: PCAModel[_T], n_components: str | float | None) -> PCAModel[_T]: ...


@overload
def _trimmed(
    model: PCAVectorModel[_V], n_components: str | float | None
) -> PCAVectorModel[_V]: ...


def _trimmed(
    model: PCAModel[Any] | PCAVectorModel[Any] | MultilinearModel[Any],
    n_components: str | float | None,
) -> PCAModel[Any] | PCAVectorModel[Any] | MultilinearModel[Any]:
    if n_components is None:
        return model.trim_components(model.n_components)
    if type(n_components) is int or type(n_components) is float:
        return model.trim_components(n_components)
    raise ValueError("n_components can be an integer or a float or None")
