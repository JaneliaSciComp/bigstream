import cv2
import logging
import numpy as np
import SimpleITK as sitk
import zarr

import bigstream.transform as bst
import bigstream.utility as ut

from bigstream import features
from bigstream.configure_irm import configure_irm
from bigstream.align_constraints import (
    DEFAULT_K,
    is_orientation_preserving,
    validate_deform_regularization_params,
    project_bspline_transform,
    validate_affine_displacement_bound,
    bound_affine_displacement,
)
from bigstream.metrics import patch_mutual_information
from bigstream.metrics import local_correlation_coefficient

from fishspot.filter import apply_foreground_mask

from functools import partial
from scipy.ndimage import zoom
from skimage.measure import ransac as skimage_ransac
from skimage.registration import phase_cross_correlation
from skimage.transform import AffineTransform


logger = logging.getLogger(__name__)


def realize_mask(image, mask, mask_percentile=(), background=None, roi=None):
    """
    Ensure that mask is an ndarray, optionally restricted to an ROI box

    Parameters
    ----------
    image : nd-array
        The image from which mask is derived

    mask : None, nd-array, tuple of floats, or function
        The mask data. If None (and no mask_percentile/roi), return None.
        If an nd-array, threshold at zero.
        If a tuple of floats, mask specified values.
        If a function, apply it.

    mask_percentile : tuple of two floats (default: ())
        If given, foreground is the intensity band between the low and high
        percentiles of `image`.

    background : float (default: None)
        If given, voxels at or below this intensity are background. The
        non-background voxels are intersected with whatever `mask` and
        `mask_percentile` select, so this narrows the foreground rather than
        replacing it.

    roi : tuple of slices (default: None)
        A voxel-space ROI on the image grid (already converted from physical
        coordinates by the caller). If given, the returned mask is restricted
        to this box (foreground only inside the ROI). May be combined with any
        of the mask forms above; the effective foreground is their intersection.

    Returns
    -------
    A mask for image, which is either None or a binary nd-array with dtype uint8
    """

    if mask is None and not mask_percentile and background is None and roi is None:
        return None

    # realize the base mask (None if only an roi was provided)
    if mask_percentile:
        if len(mask_percentile) != 2:
            raise ValueError(f'Invalid mask percentile {mask_percentile} - must be a tuple (low,high)')
        low_thresh, high_thresh = np.percentile(image, tuple(mask_percentile))
        intensity_filter = ((image > low_thresh) * (image < high_thresh)).astype(np.uint8)
    else:
        intensity_filter = None

    if background is not None:
        # always threshold the image - by here intensity_filter is already a
        # 0/1 mask, so comparing it against an intensity would empty it
        background_filter = (image > background).astype(np.uint8)
        intensity_filter = (background_filter if intensity_filter is None
                            else intensity_filter * background_filter)

    if mask is None:
        mask_filter = None
    elif isinstance(mask, np.ndarray) or isinstance(mask, zarr.Array):
        mask_filter = (mask > 0).astype(np.uint8)
    elif isinstance(mask, (tuple, list)):
        mask_filter = np.isin(image, mask, invert=True).astype(np.uint8)
    elif callable(mask):
        mask_filter = mask(image).astype(np.uint8)
    else:
        logger.warning(f'Unsupported mask type {type(mask)}')
        mask_filter = None

    if mask_filter is not None and mask_filter.shape != image.shape:
        logger.info(f'Reshape mask filter {mask_filter.shape} to match image shape: {image.shape}')
        mask_filter = zoom(mask_filter, [x/y for x,y in zip(image.shape, mask_filter.shape)], order=0)

    if intensity_filter is None and mask_filter is None:
        result = None
    elif mask_filter is None:
        result = intensity_filter
    elif intensity_filter is None:
        result = mask_filter
    else:
        result = mask_filter * intensity_filter

    # restrict the foreground to the ROI box
    if roi is not None:
        roi_mask = np.zeros(image.shape, dtype=np.uint8)
        roi_mask[roi] = 1
        if result is None:
            result = roi_mask
        elif result.shape == roi_mask.shape:
            result = result * roi_mask
        else:
            # the mask is sampled on a different grid than the image/ROI;
            # intersecting would require resampling - keep the mask as-is and warn
            logger.warning(
                f'realize_mask: mask shape {result.shape} differs from image '
                f'shape {image.shape}; ROI restriction skipped for this mask'
            )

    return result


def _phys_roi_to_voxel(roi, full_vol_shape, spacing):
    """
    Convert physical roi coordinates to voxel coordinates.

    Parameters
    ----------
    roi : tuple of floats
        The ROI box in physical units, zyx order:
        (zmin, ymin, xmin[, zmax, ymax, xmax]). If the max triple is omitted
        the box extends to the array bounds.

    full_vol_shape : tuple of int
        Full volume shape

    spacing : 1d-array
        The voxel spacing of the array (zyx)

    Returns
    -------
    (start, stop) : the ROI voxel bounds
    """
    shape = np.asarray(full_vol_shape)
    ndim = len(shape)
    spacing = np.asarray(spacing, dtype=np.float64)
    mn = np.asarray(roi[:ndim], dtype=np.float64)
    start = np.clip(np.floor(mn / spacing).astype(int), 0, shape)
    if len(roi) >= 2 * ndim:
        mx = np.asarray(roi[ndim:2 * ndim], dtype=np.float64)
        stop = np.clip(np.ceil(mx / spacing).astype(int), 0, shape)
    else:
        stop = shape.copy()
    return start, stop


def apply_alignment_spacing(
    fix,
    mov,
    fix_mask,
    mov_mask,
    fix_spacing,
    mov_spacing,
    alignment_spacing,
    context=''
):
    """
    Skip sample all images to as close to alignment_spacing as possible
    Determine new voxel spacings

    Parameters
    ----------
    fix : nd-array
        The fixed image

    mov : nd-array
        The moving image

    fix_mask : nd-array
        The fixed image mask (can be None)
        Can have a different shape than fix, but assumed to have the same
        domain or field of view

    mov_mask : nd-array
        The moving image mask (can be None)
        Can have a different shape than mov, but assumed to have the same
        domain or field of view

    fix_spacing : 1d-array
        The fixed image voxel spacing

    mov_spacing : 1d-array
        The moving image voxel spacing

    Returns
    -------
    Returns 8 values in a tuple

    1. skip sampled fixed image
    2. skip sampled moving image
    3. skip sampled fix_mask (or None)
    4. skip sampled mov_mask (or None)
    5. spacing of skip sampled fixed image
    6. spacing of skip sampled moving image
    7. spacing of skip sampled fixed mask (or None)
    8. spacing of skip sampled moving mask (or None)
    """

    # ensure spacings are floating point
    fix_spacing = fix_spacing.astype(np.float64)
    mov_spacing = mov_spacing.astype(np.float64)

    # get mask spacings
    fix_mask_spacing = None
    if fix_mask is not None:
        fix_mask_spacing = ut.relative_spacing(fix_mask.shape,
                                               fix.shape,
                                               fix_spacing)
        logger.debug((
            f'{context} '
            f'Fix shape {fix.shape}, '
            f'Fix spacing {fix_spacing}, '
            f'Fix mask shape {fix_mask.shape} => '
            f'Fix mask spacing {fix_mask_spacing} '
        ))

    mov_mask_spacing = None
    if mov_mask is not None:
        mov_mask_spacing = ut.relative_spacing(mov_mask.shape,
                                               mov.shape,
                                               mov_spacing)
        logger.debug((
            f'{context} '
            f'Mov shape {mov.shape}, '
            f'Mov spacing {mov_spacing}, '
            f'Mov mask shape {mov_mask.shape} => '
            f'Mov mask spacing {mov_mask_spacing} '
        ))

    # skip sample
    if alignment_spacing:
        resampled_fix, resampled_fix_spacing = ut.skip_sample(fix, fix_spacing, alignment_spacing)
        logger.debug((
            f'{context} '
            f'Resampled fix {fix.shape} to {resampled_fix.shape} '
            f'spacing from {alignment_spacing}/{fix_spacing} to {resampled_fix_spacing} '
        ))

        resampled_mov, resampled_mov_spacing = ut.skip_sample(mov, mov_spacing, alignment_spacing)
        logger.debug((
            f'{context} '
            f'Resampled mov {mov.shape} to {resampled_mov.shape} '
            f'spacing from {alignment_spacing}/{mov_spacing} to {resampled_mov_spacing} '
        ))
        if fix_mask is not None:
            fix_mask, fix_mask_spacing = ut.skip_sample(
                fix_mask, fix_mask_spacing, alignment_spacing,
            )
            logger.debug((
                f'{context} '
                f'Resampled fix mask to {fix_mask.shape}, '
                f'new fix mask spacing is {fix_mask_spacing} '
            ))
        if mov_mask is not None:
            mov_mask, mov_mask_spacing = ut.skip_sample(
                mov_mask, mov_mask_spacing, alignment_spacing,
            )
            logger.debug((
                f'{context} '
                f'Resampled mov mask to {mov_mask.shape}, '
                f'new mov mask spacing is {mov_mask_spacing} '
            ))
    else:
        resampled_fix, resampled_fix_spacing = (fix, fix_spacing)
        resampled_mov, resampled_mov_spacing = (mov, mov_spacing)

    return (resampled_fix, resampled_mov, fix_mask, mov_mask,
            resampled_fix_spacing, resampled_mov_spacing, fix_mask_spacing, mov_mask_spacing,)


def images_to_sitk(
    fix,
    mov,
    fix_mask,
    mov_mask,
    fix_spacing,
    mov_spacing,
    fix_mask_spacing,
    mov_mask_spacing,
    fix_origin,
    mov_origin,
):
    """
    Convert all image inputs to SimpleITK image objects

    Parameters
    ----------
    fix : nd-array
        The fixed image

    mov : nd-array
        The moving image

    fix_mask : nd-array
        The fixed image mask (can be None)

    mov_mask : nd-array
        The moving image mask (can be None)

    fix_spacing : 1d-array
        The voxel spacing of the fixed image

    mov_spacing : 1d-array
        The voxel spacing of the moving image

    fix_mask_spacing : 1d-array
        The voxel spacing of the fixed image mask (can be None)
        fix and fix_mask are assumed to have the same domain,
        but this assumption can be slightly broken after skip_sampling

    mov_mask_spacing : 1d-array
        The voxel spacing of the moving image mask (can be None)
        mov and mov_mask are assumed to have the same domain,
        but this assumption can be slightly broken after skip_sampling

    Returns
    -------
    Returns 4 values in a tuple

    1. fix image as sitk.Image object
    2. mov image as sitk.Image object
    3. fix_mask as sitk.Image object (or None)
    4. mov_mask as sitk.Image object (or None)
    """

    fix = sitk.Cast(ut.numpy_to_sitk(
        fix, fix_spacing, origin=fix_origin), sitk.sitkFloat32)
    mov = sitk.Cast(ut.numpy_to_sitk(
        mov, mov_spacing, origin=mov_origin), sitk.sitkFloat32)
    if fix_mask is not None:
        fix_mask = ut.numpy_to_sitk(
            fix_mask, fix_mask_spacing, origin=fix_origin)
    if mov_mask is not None:
        mov_mask = ut.numpy_to_sitk(
            mov_mask, mov_mask_spacing, origin=mov_origin)
    return fix, mov, fix_mask, mov_mask


def format_static_transform_data(
    transforms,
    fix,
    fix_spacing,
    fix_origin,
):
    """
    Set transform_spacings and transform_origins explicitly

    Parameters
    ----------
    transforms : list of nd-arrays
        The list of static transforms

    fix : nd-array
        The fixed image

    fix_spacing : 1d-array
        The voxel spacing of the fixed image

    fix_origin : 1d-array
        The origin of the fixed image (can be None)

    Returns
    -------
    Returns 2 values in a tuple

    1. The tuple of transform spacings
    2. The tuple of transform origins
    """

    spacings = []
    for transform in transforms:
        spacing = fix_spacing
        if len(transform.shape) not in [1, 2]:
            spacing = ut.relative_spacing(transform.shape,
                                          fix.shape,
                                          fix_spacing)
        spacings.append(spacing)
    spacings = tuple(spacings)
    origins = (fix_origin,)*len(transforms)
    return (spacings, origins)


def feature_point_ransac_affine_align(
    fix, mov,
    fix_spacing,
    mov_spacing,
    blob_sizes,
    safeguard_exceptions=True,
    alignment_spacing=None,
    max_displacement=None,
    num_sigma_max=15,
    cc_radius=12,
    nspots=5000,
    match_threshold=0.7,
    max_spot_match_distance=None,
    point_matches_threshold=50,
    max_point_matches=-1,
    align_threshold=2.0,
    diagonal_constraint=0.25,
    max_shear=None,
    spot_detection_method='fishspots',
    fix_spot_detection_kwargs={},
    mov_spot_detection_kwargs={},
    fix_spots=None,
    fix_spots_count_threshold=100,
    mov_spots=None,
    mov_spots_count_threshold=100,
    confidence=0.999,
    ransac_method='opencv',
    fix_mask=None,
    mov_mask=None,
    fix_roi=None,
    fix_mask_percentile=None,
    mov_mask_percentile=None,
    fix_origin=None,
    mov_origin=None,
    fix_background=None,
    mov_background=None,
    static_transform_list=[],
    default=None,
    context='',
    **kwargs,
):
    """
    Currently this function only works on 3D images.

    Compute an affine alignment from feature points and ransac.
    A blob detector finds feature points in fix and mov. Correspondence
    between the fix and mov point sets is estimated using neighborhood
    correlation. A ransac filter determines the affine transform that brings
    the largest number of corresponding points to the same locations.

    Several safeguards are implemented to ensure degenerate or poorly behaved
    affines won't be returned. If your alignment is returning a ValueError,
    then likely one of the safeguards is being triggered. See the
    safeguard_exceptions parameter description below for more information.
    When running this function as part of the distributed pipeline,
    safeguard_exceptions is set to False automatically.

    Parameters
    ----------
    fix : ndarray
        the fixed image

    mov : ndarray
        the moving image; `fix.ndim` must equal `mov.ndim`

    fix_spacing : 1d array
        The spacing in physical units (e.g. mm or um) between voxels
        of the fixed image.
        Length must equal `fix.ndim`

    mov_spacing : 1d array
        The spacing in physical units (e.g. mm or um) between voxels
        of the moving image.
        Length must equal `mov.ndim`

    blob_sizes : list of two floats
        The [minimum, maximum] size of feature point objects in voxel units.
        These are radii; so if your data contains features that are 10 voxels
        diameter on average, a reasonable value for this parameter would be
        [3, 7] (symmetric about a radius of 5).

    safeguard_exceptions : bool (default: True)
        When this value is True, a failed safeguard test will return a
        ValueError and a message indicating which safeguard failed.
        This behavior is desired when working with one image at a time.

        When this value if False, a failed safeguard test will print
        a warning message, but return the identity transform without
        throwing an exception. This behavior is desired when working
        with many images (or tiles/blocks) at the same time.

        Feature point detection and correspondence estimation are noisy
        algorithms. Even with ransac, it is possible that insufficient
        point detections or poor correspondence estimation will result
        in a poor affine. Several safeguards are on by default to prevent
        the return of a bad affine transform. These include:

            * too few spots found in fix or moving image
            * too few correspondences are identified between fix and moving spots
            * an affine that is too far from identity is produced

        These safeguards can all be relaxed through parameters described
        below.

    alignment_spacing : float (default: None)
        Fixed and moving images are skip sampled to a voxel spacing
        as close as possible to this value. Many alignments can be solved
        at far lower resolution than the collected data. This parameter
        can significantly speed up computation.

    max_displacement : float or zyx list (default: None)
        Bound on the per-component displacement this affine may induce
        relative to identity, in physical units, over the full extent of
        `fix`. None (the default) disables it and leaves behavior unchanged.

        An affine has no coefficient grid to constrain the way
        `deformable_align`'s `bspline_constraints` does, so a degenerate
        optimization (e.g. a block with too little foreground to anchor the
        fit) can return an affine that is individually valid - invertible,
        orientation-preserving - but wildly implausible: a large anisotropic
        scale plus a large offset. That alone does not fold anything, but
        `distributed_align` blends per-block transforms against their
        neighbours, and an outlier affine folds there the same way an
        unbounded deform amplitude does - see
        `align_constraints.blend_safe_displacement_bound`. If the
        deform step's own `max_displacement` is set, size this one with it
        in mind: their contributions add when composed, so leave headroom
        against whatever `blend_safe_displacement_bound` reports for the
        run's block overlap and spacing.

        When exceeded, the affine's deviation from identity is scaled down
        uniformly (not clipped entry-by-entry) until the bound is met -
        see `align_constraints.bound_affine_displacement`.

    num_sigma_max : scalar int (default: 15)
        The maximum number of laplacians to use in the feature point LoG detector

    cc_radius : scalar int or tuple/list of int (default: 12)
        The halfwidth of neighborhoods around feature points used to determine
        correlation and correspondence. If an int, the same value is used for all
        axes. If a tuple or list (a YAML list), its length must equal the number
        of image axes.
        Best practice is to use a tuple for anisotropic data.

    nspots : scalar int (default: 5000)
        The maximum number of feature point spots to use in each image
        If more spots are found the brightest ones are used.

    match_threshold : scalar float in range [0, 1] (default: 0.7)
        The minimum correlation two feature point neighborhoods must have to
        consider them corresponding points. This number can vary significantly
        with input data quality. Consider lowering this before lowering
        point_matches_threshold.

    max_spot_match_distance : scalar float (default: None)
        The maximum distance a fix and mov spot can be before alignment
        to still be considered matching spots; in microns. This helps
        prevent false positive correspondences.

    point_matches_threshold : scalar int (default: 50)
        Minimum number of matching points to proceed with alignment
        Finding fewer matching point pairs than this threshold is a
        safeguard test failure.

    align_threshold : scalar float (default: 2.0)
        The maximum distance two points can be to be considered aligned
        by the affine transform; in microns.

    diagonal_constraint : positive scalar float (default: 0.25)
        Diagonal entries of the affine matrix cannot be lower than
        1 - diagonal_contraint or higher than 1 + diagonal_contraint.
        Failing this condition is a safeguard test failure. Raising this
        value will allow increasingly extreme affine transforms to be
        returned.

    max_shear : positive scalar float (default: None)
        Only used when `ransac_method` is 'skimage'. The largest shear, in
        radians, a ransac model may have: the shear is the largest deviation
        from 90 degrees of the angle between two transformed axes (in 2D
        this is skimage's AffineTransform.shear). Models above it are
        rejected during the ransac search. None disables the check.

    spot_detection_method : 'fishspots' or 'gradients' (default: 'fishspots')
        How feature points are found when fix_spots / mov_spots are not given.
        'fishspots' runs the LoG / DoG blob detector
        bigstream.features.blob_detection with the spot detection kwargs
        below. 'gradients' runs bigstream.features.gradient_keypoints: local
        maxima of the gaussian gradient magnitude, with sigma
        blob_sizes[0] / sqrt(ndim) and one maximum per (2 * cc_radius + 1)
        window; the spot detection kwargs are ignored, and nspots keeps the
        points with the strongest gradient. Background is not thresholded,
        so give fix_mask / mov_mask to keep points off the background.

    fix_spot_detection_kwargs : dict (default {})
        Arguments passed to bigstream.features.blob_detection for fixed image
        See docstring for that function for valid arguments.
        You may need to modify these in order to pass the spot count threshold
        safeguards, consider doing that before lowering fix_spots_count_threshold.

    mov_spot_detection_kwargs : dict (default {})
        Arguments passed to bigstream.features.blob_detection for moving image
        See docstring for that function for valid arguments.
        You may need to modify these in order to pass the spot count threshold
        safeguards, consider doing that before lowering mov_spots_count_threshold.

    fix_spots : nd-array Nx3 (default: None)
        Skip the spot detection for the fixed image and provide your own spot coordinate

    fix_spots_count_threshold : scalar int (default: 100)
        Minimum number of fixed spots that need to exist for a valid alignment.
        Note that many times in order to have a better alignment it is better to tweak
        threshold and/or threshold_rel in fix_spot_detection_kwargs then to lower this value

    mov_spots : nd-array Nx3 (default: None)
        Skip the spot detection for the moving image and provide your own spot coordinate

    mov_spots_count_threshold : scalar int (default: 100)
        Minimum number of fixed spots that need to exist for a valid alignment.
        Note that many times in order to have a better alignment it is better to tweak
        threshold and/or threshold_rel in mov_spot_detection_kwargs then to lower this value

    fix_mask : nd-array, tuple of floats, or function (default: None)
        Spots from fixed image can only be found in the foreground of this mask.
        If an nd-array, any non-zero value is considered foreground and any
        zero value is considered background. If a tuple of floats, any voxel
        with value in the tuple is considered background. If a function, it
        must take a single nd-array argument as input and return an array
        of the same shape as the input but with dtype bool.

    mov_mask : nd-array (default: None)
        Spots from moving image can only be found in the foreground of this mask.
        If an nd-array, any non-zero value is considered foreground and any
        zero value is considered background. If a tuple of floats, any voxel
        with value in the tuple is considered background. If a function, it
        must take a single nd-array argument as input and return an array
        of the same shape as the input but with dtype bool.

    fix_origin : 1d array (default: all zeros)
        The origin of the fixed image in physical units

    mov_origin : 1d array (default: all zeros)
        The origin of the moving image in physical units

    static_transform_list : list of numpy arrays (default: [])
        Transforms applied to moving image before applying query transform
        Assumed to have the same domain as the fixed image, though sampling
        can be different. I.e. the origin and span are the same (in phyiscal
        units) but the number of voxels can be different.

    confidence : scalar float (default: 0.999)
        The ransac confidence: `confidence` for cv2.estimateAffine3D,
        `stop_probability` for skimage.measure.ransac.

    ransac_method : 'opencv' or 'skimage' (default: 'opencv')
        Which ransac estimates the affine from the matched points.
        'opencv' uses cv2.estimateAffine3D and returns the model fitted to
        the best minimal sample. 'skimage' uses skimage.measure.ransac with
        a 3D AffineTransform, which refits the final model on all inliers
        and accepts `is_data_valid` / `is_model_valid` checks. In both,
        `align_threshold` is the inlier distance and `confidence` the ransac
        confidence; every other argument comes from `kwargs`.

    default : 2d array 4x4 (default: identity)
        A default transform to return if the method fails to find a valid one

    context : string
        Additional context information for logging purposes only
        - for local alignment it contains the block index that is being processed

    **kwargs : any additional keyword arguments
        Passed to cv2.estimateAffine3D, or to skimage.measure.ransac when
        `ransac_method` is 'skimage' (for example `max_trials`, whose
        skimage default is only 100, `rng`, ).

    Returns
    -------
    affine_matrix : 2d array 4x4
        An affine matrix matching the moving image to the fixed image
    """
    logger.info(f'Ransac affine align {context} additional args: {kwargs}')
    if not diagonal_constraint > 0:
        raise ValueError(f'{context} diagonal_constraint must be positive, '
                         f'got {diagonal_constraint}')
    if max_shear is not None and not max_shear > 0:
        raise ValueError(f'{context} max_shear must be positive, '
                         f'got {max_shear}')
    initial_fix_shape = fix.shape
    initial_fix_spacing = np.asarray(fix_spacing, dtype=np.float64)
    max_displacement = validate_affine_displacement_bound(max_displacement, fix.ndim)

    # establish default
    if default is None:
        default = np.eye(fix.ndim + 1)

    # realize masks
    fix_mask = realize_mask(fix, fix_mask, mask_percentile=fix_mask_percentile, background=fix_background, roi=fix_roi)
    logger.debug(f'Realized fix mask shape {fix_mask.shape if fix_mask is not None else None}')
    mov_mask = realize_mask(mov, mov_mask, mask_percentile=mov_mask_percentile, background=mov_background)
    logger.debug(f'Realized mov mask shape {mov_mask.shape if mov_mask is not None else None}')

    # skip sample and determine mask spacings
    X = apply_alignment_spacing(
        fix, mov,
        fix_mask, mov_mask,
        fix_spacing, mov_spacing,
        alignment_spacing,
        context=context,
    )
    fix = X[0]
    mov = X[1]
    fix_mask = X[2]
    mov_mask = X[3]
    fix_spacing = X[4]
    mov_spacing = X[5]
    fix_mask_spacing = X[6]
    mov_mask_spacing = X[7]

    identity_tx = np.eye(len(fix.shape) + 1)
    if fix_mask is not None:
        initial_fix_mask_shape = fix_mask.shape
        fix_mask = bst.apply_transform(
            fix, fix_mask, fix_spacing, fix_mask_spacing,
            transform_list=[identity_tx],
            fix_origin=fix_origin,
            mov_origin=fix_origin,
        )
        logger.info(f'Resampled fix mask shape from {initial_fix_mask_shape} to {fix_mask.shape}')
        fix_mask_spacing = fix_spacing

    # apply static transforms
    if static_transform_list:
        initial_mov_shape = mov.shape
        mov = bst.apply_transform(
            fix, mov, fix_spacing, mov_spacing,
            transform_list=static_transform_list,
            fix_origin=fix_origin,
            mov_origin=mov_origin,
        )
        logger.info(f'Resampled {initial_mov_shape} mov image to fix image grid: {mov.shape}')
        if mov_mask is not None:
            mov_mask = bst.apply_transform(
                fix.astype(mov_mask.dtype), mov_mask,
                fix_spacing, mov_mask_spacing,
                transform_list=static_transform_list,
                fix_origin=fix_origin, 
                mov_origin=mov_origin,
                interpolator='0',
            )
            logger.info(f'Resampled mov image mask to fix image grid: {mov.shape}')
            mov_mask_spacing = fix_spacing
        mov_spacing = fix_spacing
    else:
        initial_mov_shape = mov.shape
        mov = bst.apply_transform(
            fix, mov, fix_spacing, mov_spacing,
            transform_list=[identity_tx],
            fix_origin=fix_origin,
            mov_origin=mov_origin,
        )
        logger.info(f'Resampled {initial_mov_shape} mov image to fix image grid: {mov.shape}')
        mov_spacing = fix_spacing
        if mov_mask is not None:
            mov_mask = bst.apply_transform(
                fix.astype(mov_mask.dtype), mov_mask,
                fix_spacing, mov_mask_spacing,
                transform_list=[identity_tx],
                fix_origin=fix_origin,
                mov_origin=mov_origin,
                interpolator='0',
            )
            mov_mask_spacing = fix_spacing

    # format inputs
    if isinstance(cc_radius, (tuple, list, np.ndarray)):
        cc_radius = tuple(int(r) for r in cc_radius)
    else:
        cc_radius = (int(cc_radius),) * fix.ndim
    A, B = blob_sizes[0], blob_sizes[1]
    if not isinstance(A, (tuple, list, np.ndarray)):
        A = (A,)*fix.ndim
    if not isinstance(B, (tuple, list, np.ndarray)):
        B = (B,)*fix.ndim
    blob_sizes = (np.array(A), np.array(B))

    if fix_spots is None:
        fix_spots = _detect_spots(fix, fix_mask, spot_detection_method,
                                  blob_sizes, num_sigma_max, cc_radius,
                                  fix_spot_detection_kwargs,
                                  context=f'{context} fixed')
    else:
        logger.info(f'{context} use provided {len(fix_spots)} fixed spots')

    if fix_mask is not None:
        fix_spots = apply_foreground_mask(fix_spots, fix_mask)

    logger.info(f'{context} - {len(fix_spots)} fixed spots')

    if len(fix_spots) < fix_spots_count_threshold:
        logger.info(f'{context} insufficient fixed spots found ({len(fix_spots)}) expected {fix_spots_count_threshold}')
        if safeguard_exceptions:
            raise ValueError('fix spot detection safeguard failed')
        else:
            logger.info(f'{context} - RANSAC failed (insufficient fix spots) - returning default affine')
            return default

    if mov_spots is None:
        mov_spots = _detect_spots(mov, mov_mask, spot_detection_method,
                                  blob_sizes, num_sigma_max, cc_radius,
                                  mov_spot_detection_kwargs,
                                  context=f'{context} moving')
    else:
        logger.info(f'{context} use provided {len(mov_spots)} moving spots')

    if mov_mask is not None:
        mov_spots = apply_foreground_mask(mov_spots, mov_mask)

    logger.info(f'{context} - {len(mov_spots)} moving spots')

    if len(mov_spots) < mov_spots_count_threshold:
        logger.info(f'{context} insufficient moving spots found ({len(mov_spots)}) expected {mov_spots_count_threshold}')
        if safeguard_exceptions:
            raise ValueError(f'{context} mov spot detection safeguard failed')
        else:
            logger.info(f'{context} - RANSAC failed (insufficient mov spots) - returning default affine')
            return default

    # sort
    logger.info(f'{context} sorting spots')
    sort_idx = np.argsort(fix_spots[:, -1])[::-1]
    fix_spots = fix_spots[sort_idx, :-1][:nspots]
    sort_idx = np.argsort(mov_spots[:, -1])[::-1]
    mov_spots = mov_spots[sort_idx, :-1][:nspots]

    # get contexts
    logger.info(f'{context} extracting contexts')
    fix_spot_contexts = features.get_contexts(fix, fix_spots, cc_radius)
    mov_spot_contexts = features.get_contexts(mov, mov_spots, cc_radius)

    # get pairwise correlations
    correlations = features.pairwise_correlation(
        fix_spot_contexts, mov_spot_contexts,
    )
    logger.info(f'{context} computed {correlations.shape} pairwise correlations: {correlations} ')

    # convert to physical units
    fix_spots = fix_spots * fix_spacing
    mov_spots = mov_spots * mov_spacing

    n_top_cc = min(point_matches_threshold, correlations.size)
    top_cc_indexes = np.argpartition(-correlations, n_top_cc - 1, axis=None)[:n_top_cc]
    top_cc_values = np.sort(correlations.flat[top_cc_indexes])[::-1]

    # get matching points
    logger.info((
        f'{context} match {len(fix_spots)} fix spots '
        f'with {len(mov_spots)} mov spots using {match_threshold} threshold '
        f'and {max_spot_match_distance} max distance '
        f'top {n_top_cc} correlations: {top_cc_values} '
    ))
    fix_spots, mov_spots, match_scores = features.match_points(
        fix_spots, mov_spots,
        correlations, match_threshold,
        max_distance=max_spot_match_distance,
    )
    logger.info(f'{context} {len(fix_spots)} - {len(mov_spots)} matched spots')
    if len(fix_spots) < point_matches_threshold or len(mov_spots) < point_matches_threshold:
        logger.info(f'{context} - insufficient point matches found - expected at least {point_matches_threshold}')
        logger.debug((
            f'{context}\n'
            f'fix spots: {fix_spots}\n'
            f'mov spots: {mov_spots}\n'
            f'match scores: {match_scores}\n'
        ))
        if safeguard_exceptions:
            raise ValueError(f'{context} point matches safeguard failed')
        else:
            logger.info(f'{context} - RANSAC failed (insufficient matches) - returning default affine')
            return default
    # align
    logger.debug((
        f'{context} Found enough spots to estimate the affine\n'
        f'fix: {fix_spots}\n'
        f'moving: {mov_spots}\n'
    ))
    if max_point_matches > 0 and len(fix_spots) > max_point_matches:
        logger.debug(f'{context} Select first {max_point_matches} spots to estimate the affine')
        fix_spots = fix_spots[:max_point_matches,:]
        mov_spots = mov_spots[:max_point_matches,:]

    Aff = _ransac_affine(fix_spots, mov_spots, align_threshold,
                         confidence, diagonal_constraint,
                         ransac_method, max_shear=max_shear,
                         context=context, **kwargs)
    if Aff is None:
        if safeguard_exceptions:
            raise ValueError(f'{context} {ransac_method} ransac found no affine')
        else:
            logger.info(f'{context} - RANSAC failed (no model found) - returning default affine')
            return default

    # ensure affine is sensible
    if np.any( np.abs(np.diag(Aff) - 1) > diagonal_constraint ):
        if safeguard_exceptions:
            raise ValueError(f'{context} diagonal_constraint safeguard failed - degenerate affine {Aff}')
        else:
            logger.info(f'{context} - RANSAC failed (degenerate affine {Aff}) - returning default affine')
            return default

    # augment matrix and return
    affine = np.eye(fix.ndim + 1)
    affine[:fix.ndim, :] = Aff
    if max_displacement is not None:
        extent = np.asarray(initial_fix_shape, dtype=np.float64) * initial_fix_spacing
        affine, _ = bound_affine_displacement(
            affine, extent, max_displacement, context=context,
        )

    logger.debug(f'{context} - RANSAC successful affine: {Aff}')
    return affine


def _detect_spots(image, mask, spot_detection_method, blob_sizes,
                  num_sigma_max, cc_radius, spot_detection_kwargs,
                  context=''):
    """
    Spots of `image` as an Nx(ndim+1) array: voxel coordinates, then the
    value used to rank them (intensity for 'fishspots', gradient magnitude
    for 'gradients').
    """
    if spot_detection_method == 'fishspots' or spot_detection_method == 'fishspot':
        num_sigma = int(min(np.max(blob_sizes[1] - blob_sizes[0]), num_sigma_max))
        assert num_sigma > 0, 'num_sigma must be greater than 0, make sure blob_sizes[1] > blob_sizes[0]'
        detection_kwargs = {
            'num_sigma':num_sigma,
            'exclude_border':cc_radius,
            **spot_detection_kwargs,
        }
        logger.debug(f'{context} spots detection using {detection_kwargs}')
        return features.blob_detection(
            image, blob_sizes[0], blob_sizes[1],
            mask=mask,
            **detection_kwargs,
        )
    elif spot_detection_method == 'gradient' or spot_detection_method == 'gradients':
        if spot_detection_kwargs:
            logger.debug(f'{context} gradients spot detection ignores '
                         f'{spot_detection_kwargs}')
        return features.gradient_keypoints(image, blob_sizes[0], cc_radius,
                                           mask=mask)
    else:
        raise ValueError(f"unknown spot_detection_method {spot_detection_method!r}; "
                         "expected 'fishspots' or 'gradients'")


def _ransac_affine(fix_spots, mov_spots, align_threshold,
                   confidence, diagonal_constraint,
                   ransac_method, max_shear=None, context='', **kwargs):
    """
    The 3x4 affine mapping `fix_spots` to `mov_spots` (physical units), or
    None when the ransac finds no model. `max_shear` is only used by the
    skimage ransac.
    """
    if ransac_method == 'opencv':
        _, Aff, _ = cv2.estimateAffine3D(
            fix_spots, mov_spots,
            ransacThreshold=align_threshold,
            confidence=confidence,
            **kwargs,
        )
        return Aff
    elif ransac_method == 'skimage':
        _is_model_valid = partial(_is_affine_valid,
                                  min_scale=1-diagonal_constraint,
                                  max_scale=1+diagonal_constraint,
                                  max_shear=max_shear)
        ransac_args = {'min_samples': fix_spots.shape[1] + 1,
                       'residual_threshold': align_threshold,
                       'stop_probability': confidence,
                       'is_model_valid': _is_model_valid,
                       **kwargs}
        model, inliers = skimage_ransac((fix_spots, mov_spots),
                                        AffineTransform, **ransac_args)
        if model is None:
            return None
        logger.info(f'{context} skimage ransac: {np.sum(inliers)} of '
                    f'{len(fix_spots)} matches are inliers')
        return model.params[:-1, :]
    else:
        raise ValueError(f"unknown ransac_method {ransac_method!r}; "
                         "expected 'opencv' or 'skimage'")


def _is_affine_valid(model, *samples, min_scale=.5, max_scale=2., max_shear=None):
    """
    skimage ransac `is_model_valid` check, called as
    `is_model_valid(model, *samples)`; the samples are not used.
    The model is finite, not degenerate, scales every axis by a factor in
    [min_scale, max_scale] and, when max_shear is given, has no shear above
    max_shear (radians).
    Works for any dimension.
    """
    params = getattr(model, "params", None)
    if params is None or not np.all(np.isfinite(params)):
        return False

    # linear part of the (ndim+1)x(ndim+1) homogeneous matrix
    linear = params[:-1, :-1]

    # Degenerate (collinear / coplanar sample points)
    if abs(np.linalg.det(linear)) < 1e-8:
        return False

    # Scale along each axis (column norms of the linear part)
    scales = np.linalg.norm(linear, axis=0)
    if not bool(np.all((scales >= min_scale) & (scales <= max_scale))):
        return False

    if max_shear is not None:
        # shear = largest deviation of a pair of axes from 90 degrees
        # (radians); in 2D this is |AffineTransform.shear|
        axes = linear / scales
        i, j = np.triu_indices(len(scales), 1)
        angles = np.arccos(np.clip(np.sum(axes[:, i] * axes[:, j], axis=0), -1, 1))
        if np.any(np.abs(np.pi / 2 - angles) > max_shear):
            return False

    return True


def random_affine_search(
    fix,
    mov,
    fix_spacing,
    mov_spacing,
    random_iterations,
    nreturn=1,
    max_translation=None,
    max_rotation=None,
    max_scale=None,
    max_shear=None,
    alignment_spacing=None,
    fix_mask=None,
    mov_mask=None,
    fix_roi=None,
    fix_mask_percentile=None,
    mov_mask_percentile=None,
    fix_origin=None,
    mov_origin=None,
    fix_background=None,
    mov_background=None,
    static_transform_list=[],
    use_patch_mutual_information=False,
    context='',
    **kwargs,
):
    """
    Apply random affine matrices within given bounds to moving image.
    This function is intended to find good initialization for a full affine
    alignment obtained by calling `affine_align`

    Parameters
    ----------
    fix : ndarray
        the fixed image

    mov : ndarray
        the moving image; `fix.ndim` must equal `mov.ndim`

    fix_spacing : 1d array
        The spacing in physical units (e.g. mm or um) between voxels
        of the fixed image.
        Length must equal `fix.ndim`

    mov_spacing : 1d array
        The spacing in physical units (e.g. mm or um) between voxels
        of the moving image.
        Length must equal `mov.ndim`

    random_iterations : int
        The number of random affine matrices to sample

    nreturn : int (default: 1)
        The number of affine matrices to return. The best scoring results
        are returned.

    max_translation : float or tuple of float
        The maximum amplitude translation allowed in random sampling.
        Specified in physical units (e.g. um or mm)
        Can be specified per axis.

    max_rotation : float or tuple of float
        The maximum amplitude rotation allowed in random sampling.
        Specified in radians
        Can be specified per axis.

    max_scale : float or tuple of float
        The maximum amplitude scaling allowed in random sampling.
        Can be specified per axis.

    max_shear : float or tuple of float
        The maximum amplitude shearing allowed in random sampling.
        Can be specified per axis.

    alignment_spacing : float (default: None)
        Fixed and moving images are skip sampled to a voxel spacing
        as close as possible to this value. Intended for very fast
        simple alignments (e.g. low amplitude motion correction)

    fix_mask : ndarray, tuple of floats, or function (default: None)
        A mask limiting metric evaluation region of the fixed image
        If an nd-array, any non-zero value is considered foreground and any
        zero value is considered background. If a tuple of floats, any voxel
        with value in the tuple is considered background. If a function, it
        must take a single nd-array argument as input and return an array
        of the same shape as the input but with dtype bool.

        If an nd-array, it is assumed to have the same domain as the fixed
        image, though sampling can be different. I.e. the origin and span
        are the same (in phyiscal units) but the number of voxels can
        be different.

    mov_mask : ndarray, tuple of floats, or function (default: None)
        A mask limiting metric evaluation region of the moving image
        If an nd-array, any non-zero value is considered foreground and any
        zero value is considered background. If a tuple of floats, any voxel
        with value in the tuple is considered background. If a function, it
        must take a single nd-array argument as input and return an array
        of the same shape as the input but with dtype bool.

        If an nd-array, it is assumed to have the same domain as the fixed
        image, though sampling can be different. I.e. the origin and span
        are the same (in phyiscal units) but the number of voxels can
        be different.

    fix_origin : 1d array (default: None)
        Origin of the fixed image.
        Length must equal `fix.ndim`

    mov_origin : 1d array (default: None)
        Origin of the moving image.
        Length must equal `mov.ndim`

    static_transform_list : list of numpy arrays (default: [])
        Transforms applied to moving image before applying query transform
        Assumed to have the same domain as the fixed image, though sampling
        can be different. I.e. the origin and span are the same (in phyiscal
        units) but the number of voxels can be different.

    use_patch_mutual_information : bool (default: False)
        Uses a custom metric function in bigstream.metrics

    **kwargs : any additional arguments
        Passed to `configure_irm` This is how you customize the metric.
        If `use_path_mutual_information` is True this is passed to
        the `patch_mutual_information` function instead.

    Returns
    -------
    best transforms : sorted list of 4x4 numpy.ndarrays (affine matrices)
        best nreturn results, first element of list is the best result
    """

    # function to help generalize parameter limits to 3d
    def expand_param_to_3d(param, null_value):
        if isinstance(param, (int, float)):
            param = (param,) * 2
        if isinstance(param, tuple):
            param += (null_value,)
        return param

    # TODO: consider moving to native 2D
    # generalize 2d inputs to 3d
    if fix.ndim == 2:
        fix = fix.reshape(fix.shape + (1,))
        mov = mov.reshape(mov.shape + (1,))
        fix_spacing = tuple(fix_spacing) + (1.,)
        mov_spacing = tuple(mov_spacing) + (1.,)
        max_translation = expand_param_to_3d(max_translation, 0)
        max_rotation = expand_param_to_3d(max_rotation, 0)
        max_scale = expand_param_to_3d(max_scale, 1)
        max_shear = expand_param_to_3d(max_shear, 0)
        if fix_mask is not None: fix_mask = fix_mask.reshape(fix_mask.shape + (1,))
        if mov_mask is not None: mov_mask = mov_mask.reshape(mov_mask.shape + (1,))
        if fix_origin is not None: fix_origin = tuple(fix_origin) + (0.,)
        if mov_origin is not None: mov_origin = tuple(mov_origin) + (0.,)

    # generate random parameters, first row is always identity
    params = np.zeros((random_iterations+1, 12))
    params[:, 6:9] = 1  # default for scale params

    def F(mx):
        return 2 * (mx * np.random.rand(random_iterations, 3)) - mx

    if max_translation: params[1:, 0:3] = F(max_translation)
    if max_rotation: params[1:, 3:6] = F(max_rotation)
    if max_scale: params[1:, 6:9] = np.e**F(np.log(max_scale))
    if max_shear: params[1:, 9:] = F(max_shear)
    center = np.array(fix.shape) / 2 * fix_spacing  # center of rotation

    # format static transform data explicitly
    a, b = format_static_transform_data(
        static_transform_list, fix, fix_spacing, fix_origin,
    )
    static_transform_spacing = a
    static_transform_origin = b

    # realize masks as arrays
    fix_mask = realize_mask(fix, fix_mask, mask_percentile=fix_mask_percentile, background=fix_background, roi=fix_roi)
    logger.debug(f'Realized fix mask shape {fix_mask.shape if fix_mask is not None else None}')
    mov_mask = realize_mask(mov, mov_mask, mask_percentile=mov_mask_percentile, background=mov_background)
    logger.debug(f'Realized mov mask shape {mov_mask.shape if mov_mask is not None else None}')

    # skip sample and determine mask spacings
    X = apply_alignment_spacing(
        fix, mov,
        fix_mask, mov_mask,
        fix_spacing, mov_spacing,
        alignment_spacing,
        context=context,
    )
    fix = X[0]
    mov = X[1]
    fix_mask = X[2]
    mov_mask = X[3]
    fix_spacing = X[4]
    mov_spacing = X[5]
    fix_mask_spacing = X[6]
    mov_mask_spacing = X[7]

    # a useful value later, storing prevents redundant function calls
    WORST_POSSIBLE_SCORE = np.finfo(np.float64).max

    # define metric evaluation
    if use_patch_mutual_information:
        # wrap patch_mi metric
        def score_affine(affine):
            # apply transform
            transform_list = static_transform_list + [affine,]
            aligned = bst.apply_transform(
                fix, mov, fix_spacing, mov_spacing,
                transform_list=transform_list,
                fix_origin=fix_origin,
                mov_origin=mov_origin,
                transform_spacing=static_transform_spacing,
                transform_origin=static_transform_origin,
            )
            mov_mask_aligned = None
            if mov_mask is not None:
                mov_mask_aligned = bst.apply_transform(
                    fix_mask, mov_mask, fix_mask_spacing, mov_mask_spacing,
                    transform_list=transform_list,
                    fix_origin=fix_origin,
                    mov_origin=mov_origin,
                    transform_spacing=static_transform_spacing,
                    transform_origin=static_transform_origin,
                    interpolator='0',
                )
            # evaluate metric
            # TODO: this function needs to be updated for different
            #       mask and image sizes
            return patch_mutual_information(
                fix, aligned, fix_spacing,
                fix_mask=fix_mask,
                mov_mask=mov_mask_aligned,
                return_metric_image=False,
                **kwargs,
            )

    # use an irm metric
    else:
        # construct irm, set images, masks, transforms
        kwargs['optimizer'] = 'LBFGS2'    # optimizer is not used, just a dummy value
        kwargs['optimizer_args'] = {}
        irm = configure_irm(context=context, **kwargs)
        fix, mov, fix_mask, mov_mask = images_to_sitk(
            fix, mov, fix_mask, mov_mask,
            fix_spacing, mov_spacing,
            fix_mask_spacing, mov_mask_spacing,
            fix_origin, mov_origin,
        )
        if fix_mask is not None: irm.SetMetricFixedMask(fix_mask)
        if mov_mask is not None: irm.SetMetricMovingMask(mov_mask)
        if static_transform_list:
            T = bst.transform_list_to_composite_transform(
                static_transform_list,
                static_transform_spacing,
                static_transform_origin,
            )
            irm.SetMovingInitialTransform(T)

        # wrap irm metric
        def score_affine(affine):
            irm.SetInitialTransform(bst.matrix_to_affine_transform(affine))
            try:
                return irm.MetricEvaluate(fix, mov)
            except Exception as e:
                return WORST_POSSIBLE_SCORE

    # score all random affines
    current_best_score = WORST_POSSIBLE_SCORE
    scores = np.empty(random_iterations + 1, dtype=np.float64)
    for iii, ppp in enumerate(params):
        scores[iii] = score_affine(bst.physical_parameters_to_affine_matrix_3d(ppp, center))
        logger.debug((
            f'{context} ITERATION: {iii} '
            f'PARAMS: {ppp} '
            f'METRIC: {scores[iii]} '
        ))
        if scores[iii] < current_best_score:
            current_best_score = scores[iii]
            logger.debug(f'{context} - best score found {iii} : {current_best_score}')

    # return top results
    partition_indx = np.argpartition(scores, nreturn)[:nreturn]
    params, scores = params[partition_indx], scores[partition_indx]
    return [bst.physical_parameters_to_affine_matrix_3d(p, center) for p in params[np.argsort(scores)]]


def affine_align(
    fix,
    mov,
    fix_spacing,
    mov_spacing,
    rigid=False,
    initial_condition=None,
    alignment_spacing=None,
    max_displacement=None,
    fix_mask=None,
    mov_mask=None,
    fix_roi=None,
    fix_mask_percentile=None,
    mov_mask_percentile=None,
    fix_origin=None,
    mov_origin=None,
    fix_background=None,
    mov_background=None,
    static_transform_list=[],
    default=None,
    final_metric_check=True,
    initial_metric_threshold=None,
    context='',
    **kwargs,
):
    """
    Affine or rigid alignment of a fixed/moving image pair.
    Lots of flexibility in speed/accuracy trade off.
    Highly configurable and useful in many contexts.

    Parameters
    ----------
    fix : ndarray
        the fixed image

    mov : ndarray
        the moving image; `fix.ndim` must equal `mov.ndim`

    fix_spacing : 1d array
        The spacing in physical units (e.g. mm or um) between voxels
        of the fixed image.
        Length must equal `fix.ndim`

    mov_spacing : 1d array
        The spacing in physical units (e.g. mm or um) between voxels
        of the moving image.
        Length must equal `mov.ndim`

    rigid : bool (default: False)
        Restrict the alignment to rigid motion only

    initial_condition : str or 4x4 ndarray (default: None)
        How to begin the optimization. String values are:
        "CENTER" - initialize with a center of mass alignment,
        "CENTER_MASKS" - initialize using the MOMENTS initializer,
        "PHASE_CORRELATION" - initialize with the translation that
        maximizes the cross-correlation of the fixed and moving images
        (useful when the images are offset by more than the capture range
        of the optimizer; falls back to the identity transform on failure).
        If a 4x4 ndarray is given the optimization
        is initialized with that transform. static_transform_list is
        ignored.

    alignment_spacing : float (default: None)
        Fixed and moving images are skip sampled to a voxel spacing
        as close as possible to this value. Intended for very fast
        simple alignments (e.g. low amplitude motion correction)

    max_displacement : float or zyx list (default: None)
        Bound on the per-component displacement this affine may induce
        relative to identity, in physical units, over the full extent of
        `fix`. None (the default) disables it and leaves behavior unchanged.

        An affine has no coefficient grid to constrain the way
        `deformable_align`'s `bspline_constraints` does, so a degenerate
        optimization (e.g. a block with too little foreground to anchor the
        fit) can return an affine that is individually valid - invertible,
        orientation-preserving - but wildly implausible: a large anisotropic
        scale plus a large offset. That alone does not fold anything, but
        `distributed_align` blends per-block transforms against their
        neighbours, and an outlier affine folds there the same way an
        unbounded deform amplitude does - see
        `align_constraints.blend_safe_displacement_bound`. If the
        deform step's own `max_displacement` is set, size this one with it
        in mind: their contributions add when composed, so leave headroom
        against whatever `blend_safe_displacement_bound` reports for the
        run's block overlap and spacing.

        When exceeded, the affine's deviation from identity is scaled down
        uniformly (not clipped entry-by-entry) until the bound is met -
        see `align_constraints.bound_affine_displacement`.

    fix_mask : ndarray, tuple of floats, or function (default: None)
        A mask limiting metric evaluation region of the fixed image
        If an nd-array, any non-zero value is considered foreground and any
        zero value is considered background. If a tuple of floats, any voxel
        with value in the tuple is considered background. If a function, it
        must take a single nd-array argument as input and return an array
        of the same shape as the input but with dtype bool.

        If an nd-array, it is assumed to have the same domain as the fixed
        image, though sampling can be different. I.e. the origin and span
        are the same (in phyiscal units) but the number of voxels can
        be different.

    mov_mask : ndarray, tuple of floats, or function (default: None)
        A mask limiting metric evaluation region of the moving image
        If an nd-array, any non-zero value is considered foreground and any
        zero value is considered background. If a tuple of floats, any voxel
        with value in the tuple is considered background. If a function, it
        must take a single nd-array argument as input and return an array
        of the same shape as the input but with dtype bool.

        If an nd-array, it is assumed to have the same domain as the fixed
        image, though sampling can be different. I.e. the origin and span
        are the same (in phyiscal units) but the number of voxels can
        be different.

    fix_origin : 1d array (default: None)
        Origin of the fixed image.
        Length must equal `fix.ndim`

    mov_origin : 1d array (default: None)
        Origin of the moving image.
        Length must equal `mov.ndim`

    static_transform_list : list of numpy arrays (default: [])
        Transforms applied to moving image before applying query transform
        Assumed to have the same domain as the fixed image, though sampling
        can be different. I.e. the origin and span are the same (in phyiscal
        units) but the number of voxels can be different.

    default : 4x4 array (default: identity matrix)
        If the optimization fails, print error message but return this value

    final_metric_check : bool (default: True)
        The metric function is checked before and after alignment. If this flag is
        True then the function will only return the optimized transform if the final metric
        value is better than the initial metric value. Otherwise it will return the default.
        If this flag is False, then the optimized transform is returned regardless.

    initial_metric_threshold : non-negative float (default: None)
        Skip the optimization and return the identity transform when the
        metric evaluated before optimization is too weak to trust, i.e. when
        `|initial_metric| < initial_metric_threshold`. None (the default)
        disables the check.

        ITK metrics are minimized, and for the similarity metrics (MMI,
        ANTS correlation) a stronger match is a more negative value, while
        0 means the images share no information. The magnitude is what
        measures how much signal the fit has to work with, so that is what
        is compared - e.g. 0.03 rejects a block whose initial MMI is -0.015
        and keeps one at -0.1.

        The case this exists for is a block where one image is nearly
        featureless (very dim tissue): the metric surface is flat, the
        optimizer drifts onto unrelated structure, and the result still
        passes `final_metric_check` because the metric did improve - from
        almost nothing. Returning identity keeps whatever the static
        transforms (e.g. a global alignment) already provide.

        Not meaningful for MeanSquares, whose values are non-negative and
        smaller is better.


    **kwargs : any additional arguments
        Passed to `configure_irm`
        This is where you would set things like:
        metric, iterations, shrink_factors, and smooth_sigmas

    Returns
    -------
    transform : 4x4 array
        The affine or rigid transform matrix matching moving to fixed
    """
    logger.info(f'Affine align {context} -> {kwargs}')
    initial_fix_shape = fix.shape
    initial_fix_spacing = np.asarray(fix_spacing, dtype=np.float64)
    max_displacement = validate_affine_displacement_bound(max_displacement, fix.ndim)
    if initial_metric_threshold is not None and not initial_metric_threshold >= 0:
        raise ValueError(('initial_metric_threshold must be None or a '
                          f'non-negative number, got {initial_metric_threshold}'))

    # determine the correct default
    if default is None:
        default = np.eye(fix.ndim + 1)
    initial_transform_given = (isinstance(initial_condition, np.ndarray) or
                               isinstance(initial_condition, zarr.Array))
    if initial_transform_given and np.all(default == np.eye(fix.ndim + 1)):
        default = initial_condition

    # format static transform data explicitly
    a, b = format_static_transform_data(
        static_transform_list, fix, fix_spacing, fix_origin,
    )
    static_transform_spacing = a
    static_transform_origin = b

    # realize masks
    fix_mask = realize_mask(fix, fix_mask, mask_percentile=fix_mask_percentile, background=fix_background, roi=fix_roi)
    logger.debug(f'Realized fix mask shape {fix_mask.shape if fix_mask is not None else None}')
    mov_mask = realize_mask(mov, mov_mask, mask_percentile=mov_mask_percentile, background=mov_background)
    logger.debug(f'Realized mov mask shape {mov_mask.shape if mov_mask is not None else None}')

    # skip sample and convert inputs to sitk images
    X = apply_alignment_spacing(
        fix, mov,
        fix_mask, mov_mask,
        fix_spacing, mov_spacing,
        alignment_spacing,
        context=context,
    )
    fix, mov, fix_mask, mov_mask = images_to_sitk(
        *X, fix_origin, mov_origin,
    )
    fix_spacing = X[4]
    mov_spacing = X[5]
    fix_mask_spacing = X[6]
    mov_mask_spacing = X[7]

    # set up registration object
    ndims = fix.GetDimension()
    logger.debug((
        f'Configure {context} IRM args: {kwargs} for {ndims}-D image registration '
        f'of a {mov.GetSize()} moving image to a {fix.GetSize()} fix image'
    ))
    irm = configure_irm(context=context, **kwargs)
    # set initial static transforms
    if static_transform_list:
        T = bst.transform_list_to_composite_transform(
            static_transform_list,
            static_transform_spacing,
            static_transform_origin,
        )
        logger.info(f'{context} composed static transforms: {T}')
        irm.SetMovingInitialTransform(T)

    if initial_transform_given:
        # convert initial transform to sitk transform object
        if rigid:
            transform = bst.matrix_to_euler_transform(initial_condition)
        else:
            transform = bst.matrix_to_affine_transform(initial_condition)
    else:
        # or, initialize with the correct empty transform type
        if rigid:
            transform = sitk.Euler2DTransform() if ndims == 2 else sitk.Euler3DTransform()
        else:
            transform = sitk.AffineTransform(ndims)

    # set transform to optimize
    if isinstance(initial_condition, str):
        logger.info(f'{context} initial condition: {initial_condition} ')
        # the MOMENTS initializer computes a center of mass and fails on an
        # all-zero (empty background) block - common in blockwise alignment.
        # Treat that as an alignment failure and return the default transform.
        try:
            if initial_condition == 'CENTER':
                transform = sitk.CenteredTransformInitializer(
                    fix,
                    mov,
                    transform,
                    sitk.CenteredTransformInitializerFilter.MOMENTS,
                )
                logger.debug(f'CENTER initial condition: {transform}')
            elif initial_condition == 'CENTER_MASKS' and fix_mask is not None and mov_mask is not None:
                transform = sitk.CenteredTransformInitializer(
                    fix_mask,
                    mov_mask,
                    transform,
                    sitk.CenteredTransformInitializerFilter.MOMENTS,
                )
                logger.debug(f'CENTER_MASKS initial condition: {transform}')
            elif initial_condition == 'PHASE_CORRELATION':
                transform = _phase_correlation_based_initial_transform(
                    fix, mov, transform, context=context,
                )
        except RuntimeError as e:
            logger.warning(
                f'{context} centered transform initializer failed ({e}); '
                'returning default transform'
            )
            return default

    # and finally set the initial transform
    irm.SetInitialTransform(transform, inPlace=True)
    # and set masks
    if fix_mask is not None:
        irm.SetMetricFixedMask(fix_mask)
    if mov_mask is not None:
        irm.SetMetricMovingMask(mov_mask)

    # execute alignment, for any exceptions return default
    try:
        initial_metric_value = irm.MetricEvaluate(fix, mov)
        if (initial_metric_threshold is not None and
                abs(initial_metric_value) < initial_metric_threshold):
            logger.warning((
                f'{context} Affine align skipped: initial metric '
                f'{initial_metric_value} is weaker than the threshold '
                f'(|initial metric| < {initial_metric_threshold}); '
                'returning identity'
            ))
            return np.eye(ndims + 1)
        irm.Execute(fix, mov)
        final_metric_value = irm.MetricEvaluate(fix, mov)
    except Exception as e:
        logger.error(f'{context} Affine align failed due to ITK exception: {e}')
        logger.info(f'{context} Affine align returning default')
        return default

    # if registration improved metric return result
    # otherwise return default
    if final_metric_check and final_metric_value > initial_metric_value:
        logger.warning((
            f'{context} Affine align optimization failed to improve metric: '
            f'initial: {initial_metric_value}, '
            f'final: {final_metric_value} '
        ))
        logger.info(f'{context} Affine align returning default')
        return default
    else:
        affine_ndarray = bst.affine_transform_to_matrix(transform)
        if max_displacement is not None:
            extent = np.asarray(initial_fix_shape, dtype=np.float64) * initial_fix_spacing
            affine_ndarray, _ = bound_affine_displacement(
                affine_ndarray, extent, max_displacement, context=context,
            )
        logger.info((
            f'{context} Affine align succeeded: '
            f'(initial_metric={initial_metric_value}, final_metric={final_metric_value}), '
            f'affine matrix: {affine_ndarray} '
        ))
        return affine_ndarray


def phase_correlation_translation(fix, mov):
    """
    Translation, in physical units and xyz order, that maps fixed physical
    points to moving physical points, T(p) = p + offset, when it is the
    integer voxel shift that maximizes the cross-correlation between the
    sitk images `fix` and `mov`. Also returns that shift in voxels, zyx.
    """
    fix_arr = sitk.GetArrayFromImage(fix).astype(np.float32)
    mov_arr = sitk.GetArrayFromImage(mov).astype(np.float32)
    if fix_arr.shape != mov_arr.shape:
        # the correlation needs equal shapes; pad the smaller image
        shape = np.maximum(fix_arr.shape, mov_arr.shape)
        fix_arr = np.pad(fix_arr, [(0, n - m) for n, m in zip(shape, fix_arr.shape)])
        mov_arr = np.pad(mov_arr, [(0, n - m) for n, m in zip(shape, mov_arr.shape)])
    shift, _, _ = phase_cross_correlation(
        fix_arr, mov_arr, normalization=None, upsample_factor=1,
    )
    # T(p) = p + (mov_origin - fix_origin) - shift * spacing
    # shift is in array order (z, y, x), sitk is (x, y, z)
    offset = (
        np.asarray(mov.GetOrigin()) - np.asarray(fix.GetOrigin())
        - np.asarray(shift)[::-1] * np.asarray(fix.GetSpacing())
    )
    return offset, shift


def _phase_correlation_based_initial_transform(fix, mov, transform, context=''):
    """
    Set the translation of `transform` to the integer voxel shift that
    maximizes the cross-correlation between the sitk images `fix` and `mov`.
    The linear part of `transform` is left untouched. If the shift cannot be
    estimated, `transform` is returned unchanged.
    """
    try:
        offset, shift = phase_correlation_translation(fix, mov)
        transform.SetTranslation(offset.tolist())
        logger.info(
            f'{context} PHASE_CORRELATION shift (voxels, zyx): {shift}, '
            f'translation (physical, xyz): {offset}'
        )
        return transform
    except Exception as e:
        logger.warning(
            f'{context} phase correlation initializer failed ({e}); '
            'using the given transform'
        )
        return transform


def deformable_align(
    fix,
    mov,
    fix_spacing,
    mov_spacing,
    control_point_spacing,
    control_point_levels,
    bspline_constraints=None,
    alignment_spacing=None,
    max_displacement=None,
    fix_mask=None,
    mov_mask=None,
    fix_roi=None,
    fix_mask_percentile=None,
    mov_mask_percentile=None,
    fix_origin=None,
    mov_origin=None,
    fix_background=None,
    mov_background=None,
    static_transform_list=[],
    default=None,
    final_metric_check=True,
    context='',
    **kwargs,
):
    """
    Register moving to fixed image with a bspline parameterized deformation field

    Parameters
    ----------
    fix : ndarray
        the fixed image

    mov : ndarray
        the moving image; `fix.ndim` must equal `mov.ndim`

    fix_spacing : 1d array
        The spacing in physical units (e.g. mm or um) between voxels
        of the fixed image.
        Length must equal `fix.ndim`

    mov_spacing : 1d array
        The spacing in physical units (e.g. mm or um) between voxels
        of the moving image.

    control_point_spacing : float or 1d array
        The spacing in physical units (e.g. mm or um) between control
        points that parameterize the deformation. Smaller means
        more precise alignment, but also longer compute time. Larger
        means shorter compute time and smoother transform, but less
        precise.

        A scalar is broadcast to every spatial axis. An array shorter
        than the image dimensionality is extended by repeating its last
        element, e.g. [128, 64] becomes [128, 64, 64] for a 3D image.
        Values are given in the same axis order as `fix_spacing` (zyx),
        which allows different control point spacing per axis to
        account for anisotropic images.

    control_point_levels : list of type int
        The optimization scales for control point spacing. E.g. if
        `control_point_spacing` is 100.0 and `control_point_levels`
        is [4, 2, 1] then method will optimize at 400.0 units control
        points spacing, then optimize again at 200.0 units, then again
        at the requested 100.0 units control point spacing.

    bspline_constraints : dict (default: None)
        If given, constrain the optimized control point coefficients to
        guarantee the deformation is locally invertible (no folding), using
        the sufficient condition of Chun & Fessler 2009. The coefficients are
        projected onto the constraint set after optimization, which can only
        make the image matching metric worse - see the logged before/after
        metric values for the cost on your data.

        None (the default) disables it and leaves behavior unchanged.

        Keys, all optional:
            'k': float or zyx list (default 0.32), per-component allowance.
                 `sum(k) < 1` is required and guarantees a jacobian
                 of at least `1 - sum(k)` everywhere. Smaller is
                 smoother and safer, larger fits the data more closely.
            'K': float or zyx list (default: same as 'k'), per-component
                 allowance for local expansion along the same axis. Set larger
                 than 'k' to permit acute expansion while still forbidding
                 collapse.
            'max_sweeps': int (default 100, or 300 when `max_displacement`
                 below is set, since alternating between the C4 slabs and
                 the displacement box converges more slowly), projection
                 iteration budget.
            'tol': float (default 1e-9), projection convergence tolerance.

    alignment_spacing : float (default: None)
        Fixed and moving images are skip sampled to a voxel spacing
        as close as possible to this value. Intended for very fast
        simple alignments (e.g. low amplitude motion correction)

    max_displacement : float or zyx list (default: None)
        Bound on the per-component displacement the projected bspline field
        may have, in physical units. None disables it. Independent of
        `bspline_constraints` - it still projects (using the default k) even
        when `bspline_constraints` is left disabled, and is not silently
        skipped. 'k' bounds derivatives, not amplitude, so without this a
        smooth but very large displacement is fully C4 compliant - and
        while such a block does not fold on its own, it folds where
        `distributed_align` blends it against a neighbour that fitted
        something different. Use
        `align_constraints.blend_safe_displacement_bound` to pick a value
        from the block overlap and voxel spacing.

    fix_mask : ndarray, tuple of floats, or function (default: None)
        A mask limiting metric evaluation region of the fixed image
        If an nd-array, any non-zero value is considered foreground and any
        zero value is considered background. If a tuple of floats, any voxel
        with value in the tuple is considered background. If a function, it
        must take a single nd-array argument as input and return an array
        of the same shape as the input but with dtype bool.

        If an nd-array, it is assumed to have the same domain as the fixed
        image, though sampling can be different. I.e. the origin and span
        are the same (in phyiscal units) but the number of voxels can
        be different.

    mov_mask : ndarray, tuple of floats, or function (default: None)
        A mask limiting metric evaluation region of the moving image
        If an nd-array, any non-zero value is considered foreground and any
        zero value is considered background. If a tuple of floats, any voxel
        with value in the tuple is considered background. If a function, it
        must take a single nd-array argument as input and return an array
        of the same shape as the input but with dtype bool.

        If an nd-array, it is assumed to have the same domain as the fixed
        image, though sampling can be different. I.e. the origin and span
        are the same (in phyiscal units) but the number of voxels can
        be different.

    fix_origin : 1d array (default: None)
        Origin of the fixed image.
        Length must equal `fix.ndim`

    mov_origin : 1d array (default: None)
        Origin of the moving image.
        Length must equal `mov.ndim`

    static_transform_list : list of numpy arrays (default: [])
        Transforms applied to moving image before applying query transform
        Assumed to have the same domain as the fixed image, though sampling
        can be different. I.e. the origin and span are the same (in phyiscal
        units) but the number of voxels can be different.

    default : any object (default: None)
        If optimization fails to improve image matching metric,
        print an error but also return this object. If None
        the parameters and displacement field for an identity
        transform are returned.

    final_metric_check : bool (default: True)
        The metric function is checked before and after alignment. If this flag is
        True then the function will only return the optimized transform if the final metric
        value is better than the initial metric value. Otherwise it will return the default.
        If this flag is False, then the optimized transform is returned regardless.

    **kwargs : any additional arguments
        Passed to `configure_irm`
        This is where you would set things like:
        metric, iterations, shrink_factors, and smooth_sigmas

    Returns
    -------
    params : 1d array
        The complete set of control point parameters concatenated
        as a 1d array.

    field : ndarray
        The displacement field parameterized by the bspline control
        points
    """
    # store initial fixed image shape
    initial_fix_shape = fix.shape
    initial_fix_spacing = fix_spacing

    # validate the local invertibility configuration before any expensive work
    max_displacement = validate_affine_displacement_bound(max_displacement, fix.ndim)
    # alternating between the C4 slabs and the displacement box converges
    # noticeably slower than C4 alone (measured: ~15 sweeps vs ~150 on a grid
    # clamped from +/-200 to +/-30), so give the combined projection a larger
    # default budget - an explicit max_sweeps in bspline_constraints still wins
    default_sweeps = 300 if max_displacement is not None else 100
    bspline_constraints = validate_deform_regularization_params(
        bspline_constraints, fix.ndim, default_sweeps=default_sweeps)

    # format static transform data explicitly
    a, b = format_static_transform_data(
        static_transform_list, fix, fix_spacing, fix_origin,
    )
    static_transform_spacing = a
    static_transform_origin = b

    # realize masks
    fix_mask = realize_mask(fix, fix_mask, mask_percentile=fix_mask_percentile, background=fix_background, roi=fix_roi)
    logger.debug(f'Realized fix mask shape {fix_mask.shape if fix_mask is not None else None}')
    mov_mask = realize_mask(mov, mov_mask, mask_percentile=mov_mask_percentile, background=mov_background)
    logger.debug(f'Realized mov mask shape {mov_mask.shape if mov_mask is not None else None}')

    # skip sample and convert inputs to sitk images
    X = apply_alignment_spacing(
        fix, mov,
        fix_mask, mov_mask,
        fix_spacing, mov_spacing,
        alignment_spacing,
        context=context,
    )
    fix, mov, fix_mask, mov_mask = images_to_sitk(
        *X, fix_origin, mov_origin,
    )
    fix_spacing = X[4]
    mov_spacing = X[5]
    fix_mask_spacing = X[6]
    mov_mask_spacing = X[7]

    # set up registration object
    irm = configure_irm(context=context, **kwargs)

    # allow control_point_spacing to be a scalar or a per-axis array; an
    # array shorter than the image dimensionality is extended by repeating
    # its last value, e.g. [64, 128] -> [64, 128, 128] for a 3D image.
    # Values are given in zyx order (matching fix_spacing), so reverse to
    # xyz to align with fix.GetSize()/fix.GetSpacing() (sitk order).
    ndim = fix.GetDimension()
    control_point_spacing = np.atleast_1d(control_point_spacing)
    if control_point_spacing.size < 1:
        raise ValueError('control_point_spacing must not be empty')
    if control_point_spacing.size > ndim:
        # truncate to the image dimensions
        control_point_spacing = control_point_spacing[:ndim]

    if control_point_spacing.size < ndim:
        control_point_spacing = np.concatenate([
            control_point_spacing,
            np.full(ndim - control_point_spacing.size, control_point_spacing[-1]),
        ])
    control_point_spacing_xyz = control_point_spacing[::-1]

    # compute initial control point grid
    initial_cp_units = control_point_spacing_xyz * control_point_levels[0]
    initial_cp_grid = [
        max(1, round(x*y/d))
        for x, y, d in zip(fix.GetSize(), fix.GetSpacing(), initial_cp_units)
    ]
    transform = sitk.BSplineTransformInitializer(
        image1=fix, transformDomainMeshSize=initial_cp_grid, order=3,
    )
    bspline_scale_factors = control_point_levels[::-1]
    logger.debug((
        f'{context} '
        f'BSpline scale factors: {bspline_scale_factors}, '
        f'initial mesh size: {fix.GetSize()}*{fix.GetSpacing()}/({control_point_spacing_xyz}*{control_point_levels[0]})={initial_cp_grid}, '
        f'BSpline transform {transform} '
    ))
    irm.SetInitialTransformAsBSpline(
        transform, inPlace=True, scaleFactors=bspline_scale_factors,
    )

    # set initial static transforms
    if static_transform_list:
        T = bst.transform_list_to_composite_transform(
            static_transform_list,
            static_transform_spacing,
            static_transform_origin,
        )
        irm.SetMovingInitialTransform(T)

    # set masks
    if fix_mask is not None:
        irm.SetMetricFixedMask(fix_mask)
    if mov_mask is not None:
        irm.SetMetricMovingMask(mov_mask)

    # now we can set the default
    if not default:
        params = np.concatenate((transform.GetFixedParameters(), transform.GetParameters()))
        field = bst.bspline_to_displacement_field(
            transform, initial_fix_shape,
            spacing=initial_fix_spacing, origin=fix_origin,
            direction=np.eye(fix.GetDimension()),
        )
        default = (params, field)

    # execute alignment, for any exceptions return default
    try:
        initial_metric_value = irm.MetricEvaluate(fix, mov)
        irm.Execute(fix, mov)
        final_metric_value = irm.MetricEvaluate(fix, mov)
        if bspline_constraints is not None or max_displacement is not None:
            # project the optimized control points onto the local
            # invertibility constraint set and/or the displacement bound,
            # then re-evaluate the metric so the value checked below belongs
            # to the transform actually returned. bspline_constraints (the
            # C4 k/K/sweeps/tol) and max_displacement are independent knobs -
            # max_displacement alone (no bspline_constraints) still projects,
            # using the default k, so the amplitude bound is not silently
            # skipped when the C4 constraint is left disabled.
            constraint = bspline_constraints or {}
            pre_projection_metric_value = final_metric_value
            projection_info = project_bspline_transform(
                transform,
                k=constraint.get('k', DEFAULT_K),
                K=constraint.get('K'),
                max_displacement=max_displacement,
                max_sweeps=constraint.get('max_sweeps', default_sweeps),
                tol=constraint.get('tol', 1e-9),
                context=context,
            )
            if (projection_info['n_violating_before'] > 0
                    or projection_info['n_clamped'] > 0):
                # MetricEvaluate reports the transform state captured during
                # Execute and does not see coefficients written afterwards, so
                # re-set the initial transform to refresh it. Without this the
                # value below is stale and final_metric_check would be scoring
                # the unprojected transform rather than the one returned.
                irm.SetInitialTransformAsBSpline(
                    transform, inPlace=True, scaleFactors=[1],
                )
                final_metric_value = irm.MetricEvaluate(fix, mov)
                logger.info((
                    f'{context} Deform align '
                    f'initial metric: {initial_metric_value}, '
                    f'final optimization metric: {pre_projection_metric_value}, '
                    f'constraint adjusted metric: {final_metric_value} '
                ))
            # the guarantee covers the bspline warp; the composite warp is
            # orientation preserving only if the static transforms are too
            flipping = [
                i for i, t in enumerate(static_transform_list)
                if np.asarray(t).ndim == 2 and not is_orientation_preserving(t)
            ]
            if flipping:
                logger.warning((
                    f'{context} static transforms at positions {flipping} are '
                    'not orientation preserving, so the composite transform '
                    'may fold even though the deformation does not'
                ))
    except Exception as e:
        logger.error(f'{context} Registration failed due to ITK exception: {e}')
        logger.info(f'{context} Returning default')
        return default

    # if registration improved metric return result
    # otherwise return default
    if final_metric_check and final_metric_value > initial_metric_value:
        logger.warning((
            f'{context} Deform align optimization failed to improve metric: '
            f'initial: {initial_metric_value}, '
            f'final: {final_metric_value} '
        ))
        logger.info(f'{context} Deform align returning default')
        return default
    else:
        params = np.concatenate((transform.GetFixedParameters(), transform.GetParameters()))
        field = bst.bspline_to_displacement_field(
            transform, initial_fix_shape,
            spacing=initial_fix_spacing, origin=fix_origin,
            direction=np.eye(fix.GetDimension()),
        )

        logger.info((
            f'{context} Deform align succeeded: '
            f'(initial_metric={initial_metric_value}, final_metric={final_metric_value}) '
        ))
        return params, field


def alignment_pipeline(
    fix,
    mov,
    fix_spacing,
    mov_spacing,
    steps,
    fix_mask=None,
    mov_mask=None,
    roi=None,
    fix_origin=None,
    mov_origin=None,
    static_transform_list=[],
    return_format='flatten',
    context='',
    **kwargs,
):
    """
    Compose random, rigid, affine, and deformable alignments with one function call

    Parameters
    ----------
    fix : ndarray
        the fixed image

    mov : ndarray
        the moving image; `fix.ndim` must equal `mov.ndim`

    fix_spacing : 1d array
        The spacing in physical units (e.g. mm or um) between voxels
        of the fixed image.
        Length must equal `fix.ndim`

    mov_spacing : 1d array
        The spacing in physical units (e.g. mm or um) between voxels
        of the moving image.

    steps : list of tuples in this form [(str, dict), (str, dict), ...]
        For each tuple, the str specifies which alignment to run. The options are:
        'ransac' : run `feature_point_ransac_affine_align`
        'random' : run `random_affine_search`
        'rigid' : run `affine_align` with `rigid=True`
        'affine' : run `affine_align`
        'deform' : run `deformable_align`
        'demons' : run `demons_align`
        'fireants_affine' : run `fireants_affine_align` (needs the optional fireants dependencies)
        'fireants_deform' : run `fireants_deformable_align` (needs the optional fireants dependencies)
        'elastix' : run `elastix_align`
        For each tuple, the dict specifies the arguments to that alignment function
        Arguments specified here override any global arguments given through kwargs
        for their specific step only.

    fix_mask : ndarray, tuple of floats, or function (default: None)
        A mask limiting metric evaluation region of the fixed image
        If an nd-array, any non-zero value is considered foreground and any
        zero value is considered background. If a tuple of floats, any voxel
        with value in the tuple is considered background. If a function, it
        must take a single nd-array argument as input and return an array
        of the same shape as the input but with dtype bool.

        If an nd-array, it is assumed to have the same domain as the fixed
        image, though sampling can be different. I.e. the origin and span
        are the same (in phyiscal units) but the number of voxels can
        be different.

    roi : tuple of floats (default: None)
        A registration ROI on the fixed image, given as a physical-coordinate
        bounding box (zmin, ymin, xmin[, zmax, ymax, xmax]) in zyx order (the
        CLI accepts it as xyz and reverses it). If provided, the fixed image
        (and any fixed-grid mask) is cropped to this box before registration so
        that only this region is registered; the fixed origin is shifted so the
        resulting transform stays in the global physical frame. The moving image
        is not cropped. Field results are embedded back into the full fixed
        domain (identity outside the ROI) before being returned.

    mov_mask : ndarray, tuple of floats, or function (default: None)
        A mask limiting metric evaluation region of the moving image
        If an nd-array, any non-zero value is considered foreground and any
        zero value is considered background. If a tuple of floats, any voxel
        with value in the tuple is considered background. If a function, it
        must take a single nd-array argument as input and return an array
        of the same shape as the input but with dtype bool.

        If an nd-array, it is assumed to have the same domain as the fixed
        image, though sampling can be different. I.e. the origin and span
        are the same (in phyiscal units) but the number of voxels can
        be different.

    fix_origin : 1d array (default: None)
        Origin of the fixed image.
        Length must equal `fix.ndim`

    mov_origin : 1d array (default: None)
        Origin of the moving image.
        Length must equal `mov.ndim`

    static_transform_list : list of numpy arrays (default: [])
        Transforms applied to moving image before applying query transform
        Assumed to have the same domain as the fixed image, though sampling
        can be different. I.e. the origin and span are the same (in phyiscal
        units) but the number of voxels can be different.

    return_format : str (default: 'flatten')
        The way in which transforms are returned to the user. Options are:
        'independent' : one transform per step is returned, no compositions
        'compressed' : adjacent affines and adjacent deforms are composed,
                       but affines are not composed with deforms. For example:
                       ['random', 'affine', 'deform', 'deform', 'affine', 'deform']
                       will return a list of 4 transforms.
        'flatten' : compose all transforms regardless of type into a single transform

    **kwargs : any additional keyword arguments
        Global arguments that apply to all alignment steps
        These are overwritten by specific arguments passed via
        the dictionaries in steps

    Returns
    -------
    transform : ndarray or tuple of ndarray
        Transform(s) aligning moving to fixed image.

        If neither 'deform' nor 'demons' is in `steps` then this is a single
        4x4 matrix -- all steps ('random', 'rigid', and/or 'affine') are composed.

        If 'deform' or 'demons' is in `steps` then this is a tuple. The first
        element is the composed 4x4 affine matrix, the second is the output of
        deformable_align or demons_align: a displacement field with shape
        equal to fix.shape + (ndim,).
    """

    # check default case
    if fix is None or mov is None:
        ndim = len(fix_spacing)
        field_steps = {'deform', 'demons', 'fireants_deform', 'elastix_deform'}
        if field_steps & {x[0] for x in steps}:
            # if a field-producing step is present, create a zero displacement field
            shape = fix.shape if fix is not None else mov.shape
            return np.zeros(shape + (ndim,), dtype=np.float32)
        else:
            # otherwise return the identity
            return np.eye(ndim + 1)

    # lazy imports so bigstream.align has no hard dependency on bigstream.contrib
    from bigstream.contrib.demons_align import demons_align
    from bigstream.contrib.elastix_align import elastix_affine_align, elastix_deformable_align
    from bigstream.contrib.fireants_align import fireants_affine_align, fireants_deformable_align

    full_fix_shape = fix.shape
    fix_spacing = np.asarray(fix_spacing, dtype=np.float64)
    if roi is not None:
        roi_start, roi_stop = _phys_roi_to_voxel(roi, full_fix_shape, fix_spacing)
        logger.info((
            f'{context} ROI {roi} crops fixed image {full_fix_shape} '
            f'at voxel bounds {roi_start}:{roi_stop} '
            f'using {fix_spacing} spacing '
        ))
        roi_voxel_coords = tuple(slice(a, b) for a, b in zip(roi_start, roi_stop))
    else:
        roi_voxel_coords = None

    # define how to run alignment functions
    a = (fix, mov, fix_spacing, mov_spacing)
    b = {'fix_mask':fix_mask, 'mov_mask':mov_mask,
         'fix_roi': roi_voxel_coords,
         'fix_origin':fix_origin, 'mov_origin':mov_origin,}
    align = {'ransac':lambda **c: feature_point_ransac_affine_align(*a, **{**b, **c}),
             'random':lambda **c: random_affine_search(*a, **{**b, **c})[0],
             'rigid': lambda **c: affine_align(*a, **{**b, **c}, rigid=True),
             'affine':lambda **c: affine_align(*a, **{**b, **c}),
             'deform':lambda **c: deformable_align(*a, **{**b, **c})[1],
             'demons':lambda **c: demons_align(*a, **{**b, **c})[1],
             'fireants_affine':lambda **c: fireants_affine_align(*a, **{**b, **c}),
             'fireants_deform':lambda **c: fireants_deformable_align(*a, **{**b, **c})[1],
             'elastix_affine':lambda **c: elastix_affine_align(*a, **{**b, **c}),
             'elastix_deform':lambda **c: elastix_deformable_align(*a, **{**b, **c})[1],
             }

    # loop over steps
    new_transforms = []
    for alignment, arguments in steps:
        logger.debug(f'{context} {alignment} args: {arguments}')
        arguments = {**kwargs, **arguments}
        # append new transforms to the static transforms
        arguments['static_transform_list'] = static_transform_list + new_transforms
        printable_args = { **arguments }
        printable_args['static_transform_list'] = [
            str(t) if t.ndim == 2 else f'{t.shape} deformfield'
            for t in arguments['static_transform_list']
        ]
        logger.debug(f'Run {context} {alignment} {printable_args}')
        alignment_result = align[alignment](context=f'{alignment} {context}', **arguments)
        logger.debug(f'Completed {context} {alignment} {printable_args}')
        new_transforms.append(alignment_result)

    # return in the requested format
    if return_format == 'independent':
        return new_transforms
    elif return_format == 'compressed':
        return bst.compress_transform_list(new_transforms, [fix_spacing,]*len(new_transforms))[0]
    elif return_format == 'flatten':
        affines_found = any(t.ndim == 2 for t in new_transforms)
        fields_found = any(t.ndim != 2 for t in new_transforms)
        if fix_origin is not None and affines_found and fields_found:
            # Write the affine as A x = L x + t (L its linear part, t its
            # translation) and let o = fix_origin. To compose A with a field,
            # compose_transform_list converts A to a field on the fix grid by
            # evaluating it at the grid positions g = index * spacing, i.e. as
            # if the grid started at 0, so each voxel gets A g - g. But the
            # voxel's physical position is o + g, so the displacement should
            # be A (o + g) - (o + g) = (L - I) (o + g) + t.
            # So the converted field is off by -(L - I) o at every voxel
            # (zero for a pure translation, growing with |o|).
            # Fix: express each affine in the grid's own frame,
            # T(-o) A T(o) with T(o) the translation by o, which maps g to
            # A (o + g) - o, so the converted field is right. This is not
            # removing o from A: only A's translation changes, by (L - I) o.
            # Affines alone compose as matrices in the physical frame, and
            # fields alone share the fix grid so o cancels between them:
            # neither case needs this.
            to_origin = np.eye(len(fix_spacing) + 1)
            to_origin[:-1, -1] = fix_origin
            from_origin = np.eye(len(fix_spacing) + 1)
            from_origin[:-1, -1] = -np.asarray(fix_origin)
            new_transforms = [
                from_origin @ t @ to_origin if t.ndim == 2 else t
                for t in new_transforms
            ]
        return bst.compose_transform_list(new_transforms, fix_spacing)


def ransac_masks_meta_align(
    fix,
    mov,
    fix_spacing,
    mov_spacing,
    steps,
    ransac_iterations,
    number_of_connected_components,
    neighborhood_radius,
    lcc_radius,
    lcc_spacing=None,
    number_of_transforms_to_return=None,
    fix_mask=None,
    mov_mask=None,
    fix_roi=None,
    fix_origin=None,
    mov_origin=None,
    static_transform_list=[],
    context='',
    **kwargs,
):
    """
    This will run the alignment_pipeline inside of a RANSAC algorithm.
    Random sampling is over the foreground mask for the fixed image. That is, for each
    RANSAC iteration, the alignment pipeline is run using a randomly generated foreground
    mask for the fixed image. When an alignment is complete, the local correlation coefficient (LCC)
    is computed around every voxel. A well aligned voxel is assumed to have LCC comparable
    to the median LCC of voxels in the ransac mask foreground region. The number of
    well aligned voxels is counted across the entire image. Results across ransac iterations
    are sorted according to this count.

    Random foreground masks are generated by randomly selecting points and drawing
    rectangular neighborhoods around them.

    This algorithm is useful for registering two images that have some shared content,
    but also content that is not shared (e.g., artifacts, non-overlapping field of view, etc.),
    or for pairs of images where the extent of shared content is difficult to determine or not
    known in advance. Generally it makes more sense to run this algorithm with affine alignment
    pipelines rather than deformations.

    The function inputs are the same as for the alignment_pipeline, with the addition of parameters
    related to the outer ransac loop. For example, the foreground mask number of connected components
    and their size.

    Parameters
    ----------
    fix : ndarray
        the fixed image

    mov : ndarray
        the moving image; `fix.ndim` must equal `mov.ndim`

    fix_spacing : 1d array
        The spacing in physical units (e.g. mm or um) between voxels
        of the fixed image.
        Length must equal `fix.ndim`

    mov_spacing : 1d array
        The spacing in physical units (e.g. mm or um) between voxels
        of the moving image.

    steps : list of tuples in this form [(str, dict), (str, dict), ...]
        For each tuple, the str specifies which alignment to run. The options are:
        'ransac' : run `feature_point_ransac_affine_align`
        'random' : run `random_affine_search`
        'rigid' : run `affine_align` with `rigid=True`
        'affine' : run `affine_align`
        'deform' : run `deformable_align`
        'demons' : run `demons_align`
        'fireants_affine' : run `fireants_affine_align` (needs the optional fireants dependencies)
        'fireants_deform' : run `fireants_deformable_align` (needs the optional fireants dependencies)
        'elastix_affine' : run `elastix_affine_align`
        'elastix_deform' : run `elastix_deformable_align`
        For each tuple, the dict specifies the arguments to that alignment function
        Arguments specified here override any global arguments given through kwargs
        for their specific step only.

    ransac_iterations : int
        The number of ransac outer loop iterations to run, i.e., the number of
        foreground mask samples to try.

    number_of_connected_components : int or tuple of two ints
        The number of randomly selected points around which to draw neighborhoods
        for random foreground mask generation. If a tuple of two ints, then the number
        of connected components is randomly sampled between the two values (inclusive).

    neighborhood_radius : float
        A number in physical units (e.g., microns) that determines the size of foreground
        mask neighborhoods.

    lcc_radius : float
        A number in physical units (e.g., microns) that determines the size of neighborhoods
        for the local correlation coefficient metric calculation.

    lcc_spacing : float (default: None)
        The lcc calculation is expensive. You may want to speed it up by only evaluating
        it at a subset of voxels. lcc_spacing is a number in physical units (e.g. microns)
        that determines a spacing between lcc evaluation points. Increase this number
        to make the lcc step faster, but also less robust. If None, then no skip sampling
        is done.

    number_of_transforms_to_return : int (default: None)
        The top number_of_transforms_to_return transforms with respect to the well matched
        voxels score are returned. If None, all transforms are returned, sorted by their score.

    fix_mask : ndarray, tuple of floats, or function (default: None)
        A mask limiting metric evaluation region of the fixed image
        If an nd-array, any non-zero value is considered foreground and any
        zero value is considered background. If a tuple of floats, any voxel
        with value in the tuple is considered background. If a function, it
        must take a single nd-array argument as input and return an array
        of the same shape as the input but with dtype bool.

        If an nd-array, it is assumed to have the same domain as the fixed
        image, though sampling can be different. I.e. the origin and span
        are the same (in phyiscal units) but the number of voxels can
        be different.

        ransac sample foreground masks will be subsets of this global foreground
        mask.

    mov_mask : ndarray, tuple of floats, or function (default: None)
        A mask limiting metric evaluation region of the moving image
        If an nd-array, any non-zero value is considered foreground and any
        zero value is considered background. If a tuple of floats, any voxel
        with value in the tuple is considered background. If a function, it
        must take a single nd-array argument as input and return an array
        of the same shape as the input but with dtype bool.

        If an nd-array, it is assumed to have the same domain as the fixed
        image, though sampling can be different. I.e. the origin and span
        are the same (in phyiscal units) but the number of voxels can
        be different.

        ransac sample foreground masks will be intersected with this global
        foreground mask.

    fix_origin : 1d array (default: None)
        Origin of the fixed image.
        Length must equal `fix.ndim`

    mov_origin : 1d array (default: None)
        Origin of the moving image.
        Length must equal `mov.ndim`

    static_transform_list : list of numpy arrays (default: [])
        Transforms applied to moving image before applying query transform
        Assumed to have the same domain as the fixed image, though sampling
        can be different. I.e. the origin and span are the same (in phyiscal
        units) but the number of voxels can be different.

    **kwargs : any additional keyword arguments
        Global arguments that apply to all alignment steps
        These are overwritten by specific arguments passed via
        the dictionaries in steps

    Returns
    -------
    list_of_transforms : list of ndarray
        A list of transforms, length determined by the number_of_transforms_to_return
        parameter.

    scores : list of float
        Parallel list to list_of_transforms. The scores for each transform
    """

    # realize masks
    fix_mask = realize_mask(fix, fix_mask, roi=fix_roi)
    mov_mask = realize_mask(mov, mov_mask)

    # determine skip sampling
    if lcc_spacing is None: lcc_spacing = fix_spacing
    skip_values = np.round( lcc_spacing / fix_spacing ).astype(int)
    skip_sampling = tuple(slice(None, None, x) for x in skip_values)

    # get baseline lcc image
    identity_aligned = bst.apply_transform(
        fix[skip_sampling], mov,
        fix_spacing * skip_values, mov_spacing,
        transform_list=static_transform_list + [np.eye(fix.ndim+1),],
        fix_origin=fix_origin,
        mov_origin=mov_origin,
    )
    _, identity_lcc_image = local_correlation_coefficient(
        fix[skip_sampling], identity_aligned,
        fix_spacing * skip_values,
        lcc_radius, return_image=True,
    )
    if fix_mask is not None:
        identity_lcc_image = identity_lcc_image * fix_mask[skip_sampling]

    # create containers for the ransac related components
    transforms, scores = [], []
    ransac_mask = np.empty(fix.shape, dtype=np.uint8)
    radius = np.round(neighborhood_radius / fix_spacing).astype(int)

    # start the ransac loop
    for iii in range(ransac_iterations):

        # determine the number of connected components for this iteration mask
        if isinstance(number_of_connected_components, (tuple,)):
            low, high = number_of_connected_components
            ncc = np.random.randint(low=low, high=high+1)
        else:
            ncc = number_of_connected_components

        # get the foreground points
        if fix_mask is None:
            points = np.random.randint(low=0, high=fix.shape, size=(ncc, fix.ndim))
        else:
            points = []
            while len(points) < ncc:
                point = np.random.randint(low=0, high=fix.shape, size=(1, fix.ndim))[0]
                _point = tuple(slice(x, x+1) for x in point)
                if fix_mask[_point]:
                    points.append(point)
            points = np.array(points)

        # create the foreground mask
        ransac_mask[...] = 0
        for point in points:
            neighborhood = tuple(slice(max(0, x-r), x+r+1) for x, r in zip(point, radius))
            ransac_mask[neighborhood] = 1
        if fix_mask is not None:
            ransac_mask = ransac_mask * fix_mask

        # call the alignment pipeline
        transform = alignment_pipeline(
            fix, mov, fix_spacing, mov_spacing, steps,
            fix_mask=ransac_mask,
            mov_mask=mov_mask,
            fix_origin=fix_origin,
            mov_origin=mov_origin,
            static_transform_list=static_transform_list,
            return_format='flatten',
            **kwargs,
        )

        # apply the transform    NOTE: static_transform_list spacings not considered, latent bug
        aligned = bst.apply_transform(
                fix[skip_sampling], mov,
                fix_spacing * skip_values, mov_spacing,
                transform_list=static_transform_list + [transform,],
                fix_origin=fix_origin,
                mov_origin=mov_origin,
        )

        # get the LCCs
        _, lcc_image = local_correlation_coefficient(
            fix[skip_sampling], aligned,
            fix_spacing * skip_values,
            lcc_radius, return_image=True,
        )
        if fix_mask is not None:
            lcc_image = lcc_image * fix_mask[skip_sampling]

        # count the improved voxels
        score = np.nansum( (lcc_image > identity_lcc_image).astype(np.uint32) )

        # store result
        transforms.append(transform)
        scores.append(score)

    # sort the transforms by score
    sort_indices = np.argsort(scores)[::-1]
    scores = np.array(scores)[sort_indices]
    transforms = np.array(transforms)[sort_indices]

    # return
    if number_of_transforms_to_return is not None:
        X = number_of_transforms_to_return
        return transforms[:X], scores[:X]
    else:
        return transforms, scores

