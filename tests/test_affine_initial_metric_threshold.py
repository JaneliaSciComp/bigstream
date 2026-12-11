"""
Tests for `initial_metric_threshold` on `affine_align`.

The regression this exists for: a local-align block whose fixed image is
nearly featureless (dim tissue) starts with an MMI around -0.015. The
optimizer drifts tens of microns onto unrelated structure, and the result
still passes `final_metric_check` because the metric improved - from almost
nothing. With the threshold set, such a block returns identity instead.
"""
import numpy as np
import pytest
from scipy import ndimage as ndi

from bigstream.align import affine_align


SPACING = np.array([1.0, 1.0])
SHIFT = (3.0, -2.0)
AFFINE_ARGS = dict(
    metric='MMI',
    optimizer='RSGD',
    optimizer_args={'learningRate': 0.5, 'minStep': 1e-4,
                    'numberOfIterations': 100},
    shrink_factors=(2, 1),
    smooth_sigmas=(1.0, 0.0),
)


def _textured_pair():
    rng = np.random.default_rng(0)
    fix = ndi.gaussian_filter(rng.random((96, 96)), 2.0).astype(np.float32)
    fix = (fix - fix.min()) / (fix.max() - fix.min()) * 1000
    mov = ndi.shift(fix, SHIFT, order=1, mode='nearest').astype(np.float32)
    return fix, mov


def _initial_metric_magnitude(fix, mov):
    # run once with logging of the initial metric by aligning without a
    # threshold; the magnitude only needs to be bracketed, so evaluate it
    # through a threshold sweep instead of reaching into ITK
    for t in np.logspace(-4, 1, 51):
        A = affine_align(fix, mov, SPACING, SPACING,
                         initial_metric_threshold=t, **AFFINE_ARGS)
        if np.allclose(A, np.eye(3)):
            return t
    return None


def test_none_keeps_the_existing_behaviour():
    fix, mov = _textured_pair()
    A = affine_align(fix, mov, SPACING, SPACING, **AFFINE_ARGS)
    assert not np.allclose(A, np.eye(3)), 'the shifted pair should align'
    # moving was shifted by SHIFT, so the fitted translation recovers it
    np.testing.assert_allclose(A[:2, 2], SHIFT, atol=0.5)


def test_threshold_below_the_initial_metric_still_aligns():
    fix, mov = _textured_pair()
    A = affine_align(fix, mov, SPACING, SPACING,
                     initial_metric_threshold=1e-6, **AFFINE_ARGS)
    np.testing.assert_allclose(A[:2, 2], SHIFT, atol=0.5)


def test_threshold_above_the_initial_metric_returns_identity():
    fix, mov = _textured_pair()
    A = affine_align(fix, mov, SPACING, SPACING,
                     initial_metric_threshold=10.0, **AFFINE_ARGS)
    np.testing.assert_array_equal(A, np.eye(3))


def test_threshold_compares_the_magnitude_of_a_negative_metric():
    # MMI is negative; a threshold between 0 and |initial MMI| must keep the
    # alignment, one above it must skip it - i.e. the sign is not compared
    fix, mov = _textured_pair()
    cut = _initial_metric_magnitude(fix, mov)
    assert cut is not None and cut > 1e-4
    below = affine_align(fix, mov, SPACING, SPACING,
                         initial_metric_threshold=cut / 2, **AFFINE_ARGS)
    assert not np.allclose(below, np.eye(3))


def test_threshold_returns_identity_even_with_an_initial_condition():
    fix, mov = _textured_pair()
    init = np.eye(3)
    init[:2, 2] = (1.0, 1.0)
    A = affine_align(fix, mov, SPACING, SPACING, initial_condition=init,
                     initial_metric_threshold=10.0, **AFFINE_ARGS)
    np.testing.assert_array_equal(A, np.eye(3))


@pytest.mark.parametrize('bad', [-0.01, float('nan')])
def test_negative_or_nan_threshold_is_rejected(bad):
    fix, mov = _textured_pair()
    with pytest.raises(ValueError, match='initial_metric_threshold'):
        affine_align(fix, mov, SPACING, SPACING,
                     initial_metric_threshold=bad, **AFFINE_ARGS)
