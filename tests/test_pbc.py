"""Tests for periodic boundary conditions and the minimum-image convention."""
from __future__ import annotations

import numpy as np
import pytest

from mdlj.pbc import (
    apply_pbc,
    min_image_distance,
    min_image_vec,
    pairwise_min_image,
)


L = 10.0


def test_apply_pbc_wraps_into_box():
    pos = np.array([[11.0, -1.0, 5.0],
                    [20.5, 0.0, -0.1]])
    wrapped = apply_pbc(pos, L)
    assert np.all(wrapped >= 0.0)
    assert np.all(wrapped < L)
    # Identity check on a known case
    np.testing.assert_allclose(wrapped[0], [1.0, 9.0, 5.0])


def test_apply_pbc_idempotent_inside_box():
    rng = np.random.default_rng(0)
    pos = rng.uniform(0.0, L, size=(50, 3))
    np.testing.assert_allclose(apply_pbc(pos, L), pos)


def test_min_image_vec_short_separation():
    p1 = np.array([0.1, 0.0, 0.0])
    p2 = np.array([9.9, 0.0, 0.0])
    delta = min_image_vec(p1, p2, L)
    # The minimum-image displacement is +0.2, not -9.8
    np.testing.assert_allclose(delta, [0.2, 0.0, 0.0])


def test_min_image_distance_never_exceeds_half_box():
    rng = np.random.default_rng(1)
    pos = rng.uniform(0.0, L, size=(20, 3))
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            d = min_image_distance(pos[i], pos[j], L)
            assert d <= np.sqrt(3.0) * 0.5 * L + 1e-12


def test_pairwise_min_image_consistent_with_pairwise_calls():
    rng = np.random.default_rng(2)
    pos = rng.uniform(0.0, L, size=(8, 3))
    delta = pairwise_min_image(pos, L)
    for i in range(len(pos)):
        for j in range(len(pos)):
            np.testing.assert_allclose(
                delta[i, j], min_image_vec(pos[i], pos[j], L), atol=1e-12
            )


def test_pairwise_min_image_antisymmetric():
    rng = np.random.default_rng(3)
    pos = rng.uniform(0.0, L, size=(6, 3))
    delta = pairwise_min_image(pos, L)
    np.testing.assert_allclose(delta, -np.swapaxes(delta, 0, 1), atol=1e-12)
