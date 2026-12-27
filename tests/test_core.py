"""Numerical validation of the LaserCal calibration core."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lasercal.core import (
    DEFAULT_LINE_LENGTH_CM,
    CalibrationError,
    calibrate_cross,
    measure_distance,
    pixel_to_world,
    reference_summary,
)
from tests.helpers import (
    LENGTH1_CM,
    LENGTH2_CM,
    TEST_SEGMENTS,
    build_geometry,
)

TRANSFORMS = [
    pytest.param(0.0, 8.0, 8.0, 0.0, id="isotropic-axis-aligned"),
    pytest.param(23.0, 7.5, 4.2, 1.3, id="rotated-anisotropic-sheared"),
    pytest.param(-37.0, 4.0, 9.0, -1.1, id="negative-rotation-shear"),
    pytest.param(90.0, 6.0, 3.0, 0.5, id="right-angle-rotation"),
    pytest.param(141.0, 5.5, 7.0, 2.0, id="large-rotation"),
]


def _calibrate_geometry(geometry, length1=LENGTH1_CM, length2=LENGTH2_CM):
    l1a, l1b = geometry["line1_px"]
    l2a, l2b = geometry["line2_px"]
    return calibrate_cross(
        l1a,
        l1b,
        l2a,
        l2b,
        length1_cm=length1,
        length2_cm=length2,
        image_size=(geometry["width"], geometry["height"]),
    )


@pytest.mark.parametrize("angle_deg,sx,sy,shear", TRANSFORMS)
def test_affine_calibration_recovers_known_distances(angle_deg, sx, sy, shear):
    geometry = build_geometry(angle_deg=angle_deg, sx=sx, sy=sy, shear=shear)
    model = _calibrate_geometry(geometry)
    to_pixel = geometry["to_pixel"]

    for start, end, expected_cm in TEST_SEGMENTS:
        result = model.measure(to_pixel(start), to_pixel(end))
        assert result.distance_cm == pytest.approx(expected_cm, rel=1e-9, abs=1e-9)
        assert result.distance_mm == pytest.approx(expected_cm * 10.0, rel=1e-9, abs=1e-9)

    l1a, l1b = geometry["line1_px"]
    l2a, l2b = geometry["line2_px"]
    assert model.measure(l1a, l1b).distance_cm == pytest.approx(LENGTH1_CM, abs=1e-9)
    assert model.measure(l2a, l2b).distance_cm == pytest.approx(LENGTH2_CM, abs=1e-9)

    w_l1a = np.array(model.pixel_to_world(l1a))
    w_l1b = np.array(model.pixel_to_world(l1b))
    w_l2a = np.array(model.pixel_to_world(l2a))
    w_l2b = np.array(model.pixel_to_world(l2b))
    v1 = w_l1b - w_l1a
    v2 = w_l2b - w_l2a
    assert float(np.dot(v1, v2)) == pytest.approx(0.0, abs=1e-9)
    assert float(np.linalg.norm(v1)) == pytest.approx(LENGTH1_CM, abs=1e-9)
    assert float(np.linalg.norm(v2)) == pytest.approx(LENGTH2_CM, abs=1e-9)

    measured_intersection = np.array(model.pixel_to_world(model.intersection))
    expected_intersection = np.array(model.pixel_to_world(geometry["intersection_px"]))
    assert np.allclose(measured_intersection, expected_intersection, atol=1e-9)


def test_intersection_is_not_assumed_to_be_a_midpoint():
    geometry = build_geometry()
    model = _calibrate_geometry(geometry)

    assert model.split1 == pytest.approx(27.0 / 65.0, abs=1e-12)
    assert model.split2 == pytest.approx(22.0 / 55.0, abs=1e-12)
    assert model.split1 != pytest.approx(0.5, abs=0.01)
    assert model.split2 != pytest.approx(0.5, abs=0.01)
    assert np.allclose(model.intersection, geometry["intersection_px"], atol=1e-9)

    world_intersection = model.pixel_to_world(model.intersection)
    world_l1a = model.pixel_to_world(geometry["line1_px"][0])
    world_l1b = model.pixel_to_world(geometry["line1_px"][1])
    assert np.linalg.norm(np.array(world_intersection) - np.array(world_l1a)) != pytest.approx(
        np.linalg.norm(np.array(world_l1b) - np.array(world_intersection)), abs=1.0
    )


def test_affine_correction_is_not_an_average_of_px_per_cm_ratios():
    # Horizontal scale 5 px/cm, vertical scale 15 px/cm for two 60 cm lines.
    # Averaging ratios gives 10 px/cm, which would call the 300 px horizontal
    # reference 30 cm instead of its actual 60 cm.
    model = calibrate_cross(
        (100.0, 400.0),
        (400.0, 400.0),
        (250.0, 0.0),
        (250.0, 900.0),
        length1_cm=60.0,
        length2_cm=60.0,
        image_size=(500, 950),
    )
    horizontal = model.measure((100.0, 400.0), (400.0, 400.0))
    vertical = model.measure((250.0, 0.0), (250.0, 900.0))
    diagonal = model.measure((100.0, 400.0), (250.0, 0.0))
    flipped_diagonal = model.measure((250.0, 0.0), (100.0, 400.0))
    assert horizontal.distance_cm == pytest.approx(60.0, abs=1e-9)
    assert vertical.distance_cm == pytest.approx(60.0, abs=1e-9)
    # Pixel delta (150, -400) is (30 cm, -80/3 cm); an averaged 10 px/cm
    # scale would instead give 10 px/cm -> hypot(15, 40) = 42.72 cm.
    expected_diagonal = math.hypot(150.0 / 5.0, 400.0 / 15.0)
    assert diagonal.distance_cm == pytest.approx(expected_diagonal, abs=1e-9)
    assert flipped_diagonal.distance_cm == pytest.approx(expected_diagonal, abs=1e-9)
    assert diagonal.distance_mm == pytest.approx(expected_diagonal * 10.0, abs=1e-9)
    assert diagonal.distance_cm != pytest.approx(math.hypot(15.0, 40.0), abs=0.1)


def test_independent_reference_lengths_scale_correctly():
    geometry = build_geometry()
    base = _calibrate_geometry(geometry, length1=65.0, length2=55.0)
    longer_second = _calibrate_geometry(geometry, length1=65.0, length2=110.0)
    l1a, l1b = geometry["line1_px"]
    l2a, l2b = geometry["line2_px"]

    assert base.measure(l1a, l1b).distance_cm == pytest.approx(65.0, abs=1e-9)
    assert longer_second.measure(l1a, l1b).distance_cm == pytest.approx(65.0, abs=1e-9)
    assert base.measure(l2a, l2b).distance_cm == pytest.approx(55.0, abs=1e-9)
    assert longer_second.measure(l2a, l2b).distance_cm == pytest.approx(110.0, abs=1e-9)

    start, end, expected = TEST_SEGMENTS[0]
    ratio = longer_second.measure(geometry["to_pixel"](start), geometry["to_pixel"](end)).distance_cm
    assert ratio == pytest.approx(expected, abs=1e-9)


def test_default_length_is_65cm_for_both_lines():
    assert DEFAULT_LINE_LENGTH_CM == 65.0
    model = calibrate_cross((100.0, 300.0), (800.0, 300.0), (500.0, 100.0), (500.0, 700.0))
    assert model.length1_cm == 65.0
    assert model.length2_cm == 65.0
    assert model.measure((100.0, 300.0), (800.0, 300.0)).distance_cm == pytest.approx(65.0)
    assert model.measure((500.0, 100.0), (500.0, 700.0)).distance_cm == pytest.approx(65.0)


def test_extreme_positive_lengths_are_accepted_with_warning():
    model = calibrate_cross(
        (100.0, 300.0),
        (800.0, 300.0),
        (450.0, 100.0),
        (450.0, 700.0),
        length1_cm=0.001,
        length2_cm=1_000_000.0,
        image_size=(1000, 900),
    )
    assert model.measure((100.0, 300.0), (800.0, 300.0)).distance_cm == pytest.approx(
        0.001, rel=1e-9
    )
    assert model.measure((450.0, 100.0), (450.0, 700.0)).distance_cm == pytest.approx(
        1_000_000.0, rel=1e-9
    )
    assert model.warnings


def test_pixel_world_roundtrip_and_batch_mapping():
    geometry = build_geometry()
    model = _calibrate_geometry(geometry)
    points = np.array([geometry["to_pixel"](start) for start, _, _ in TEST_SEGMENTS])
    world = pixel_to_world(model, points)
    assert world.shape == (len(TEST_SEGMENTS), 2)
    single = pixel_to_world(model, points[0])
    assert single.shape == (2,)
    assert np.allclose(single, world[0], atol=1e-12)

    for px in points[:3]:
        mapped = model.pixel_to_world(px)
        back = model.world_to_pixel(mapped)
        assert np.allclose(back, px, atol=1e-9)


def test_measurement_zero_length_and_symmetry():
    model = calibrate_cross((100.0, 300.0), (800.0, 300.0), (500.0, 100.0), (500.0, 700.0), 65, 65)
    zero = measure_distance(model, (400.0, 420.0), (400.0, 420.0))
    assert zero.distance_cm == 0.0
    assert zero.distance_mm == 0.0
    forward = model.measure((100.0, 450.0), (700.0, 450.0))
    backward = model.measure((700.0, 450.0), (100.0, 450.0))
    assert forward.distance_cm == pytest.approx(backward.distance_cm, abs=1e-12)


def test_non_orthogonal_image_angle_is_corrected_to_orthogonal_world_axes():
    # Perpendicular physical lines can appear non-perpendicular in an affine image.
    model = calibrate_cross(
        (100.0, 300.0),
        (700.0, 300.0),
        (300.0, 100.0),
        (500.0, 650.0),
        length1_cm=65.0,
        length2_cm=65.0,
        image_size=(900, 800),
    )
    assert model.pixel_angle_deg != pytest.approx(90.0, abs=0.5)
    w1 = np.array(model.pixel_to_world((700.0, 300.0))) - np.array(
        model.pixel_to_world((100.0, 300.0))
    )
    w2 = np.array(model.pixel_to_world((500.0, 650.0))) - np.array(
        model.pixel_to_world((300.0, 100.0))
    )
    assert float(np.dot(w1, w2)) == pytest.approx(0.0, abs=1e-9)
    assert float(np.linalg.norm(w1)) == pytest.approx(65.0, abs=1e-9)
    assert float(np.linalg.norm(w2)) == pytest.approx(65.0, abs=1e-9)


def test_reference_summary_contains_expected_diagnostics():
    geometry = build_geometry()
    model = _calibrate_geometry(geometry)
    summary = reference_summary(model)
    assert summary["intersection_px"] == pytest.approx(list(model.intersection))
    assert summary["line1_px_per_cm"] == pytest.approx(
        model.pixel_length1 / model.length1_cm, rel=1e-12
    )
    assert summary["condition_number"] > 1.0
    assert summary["warnings"] == list(model.warnings)


@pytest.mark.parametrize("length", [0.0, -1.0, -0.001, float("nan"), float("inf"), "abc", None])
def test_invalid_lengths_are_rejected(length):
    with pytest.raises(CalibrationError):
        calibrate_cross(
            (100.0, 300.0),
            (800.0, 300.0),
            (500.0, 100.0),
            (500.0, 700.0),
            length1_cm=length,
            length2_cm=65.0,
        )
    with pytest.raises(CalibrationError):
        calibrate_cross(
            (100.0, 300.0),
            (800.0, 300.0),
            (500.0, 100.0),
            (500.0, 700.0),
            length1_cm=65.0,
            length2_cm=length,
        )


@pytest.mark.parametrize("bad_point", [(float("nan"), 100.0), (100.0, float("inf")), (1, 2, 3), "bad"])
def test_invalid_point_coordinates_are_rejected(bad_point):
    with pytest.raises(CalibrationError):
        calibrate_cross(bad_point, (800.0, 300.0), (500.0, 100.0), (500.0, 700.0))


def test_points_outside_image_are_rejected():
    with pytest.raises(CalibrationError, match="outside the image"):
        calibrate_cross(
            (-1.0, 300.0),
            (800.0, 300.0),
            (500.0, 100.0),
            (500.0, 700.0),
            image_size=(1000, 900),
        )
    with pytest.raises(CalibrationError, match="outside the image"):
        calibrate_cross(
            (100.0, 300.0),
            (1000.0, 300.0),
            (500.0, 100.0),
            (500.0, 700.0),
            image_size=(1000, 900),
        )


def test_coincident_line_endpoints_are_rejected():
    with pytest.raises(CalibrationError, match="Line 1 start and end"):
        calibrate_cross((100.0, 300.0), (100.0, 300.0), (500.0, 100.0), (500.0, 700.0))
    with pytest.raises(CalibrationError, match="Line 2 start and end"):
        calibrate_cross((100.0, 300.0), (800.0, 300.0), (500.0, 100.0), (500.0, 100.0))


def test_parallel_and_nearly_parallel_lines_are_rejected():
    with pytest.raises(CalibrationError, match="parallel"):
        calibrate_cross((100.0, 100.0), (800.0, 100.0), (100.0, 300.0), (800.0, 300.0))
    with pytest.raises(CalibrationError, match="parallel"):
        calibrate_cross((100.0, 100.0), (800.0, 100.0), (100.0, 101.0), (800.0, 101.02))
    with pytest.raises(CalibrationError, match="parallel"):
        calibrate_cross((100.0, 100.0), (800.0, 100.0), (800.0, 500.0), (100.0, 500.0))


def test_lines_must_cross_between_their_selected_endpoints():
    with pytest.raises(CalibrationError, match="do not cross between"):
        calibrate_cross((100.0, 300.0), (500.0, 300.0), (700.0, 100.0), (700.0, 500.0))
    with pytest.raises(CalibrationError, match="do not cross between"):
        calibrate_cross((100.0, 100.0), (800.0, 100.0), (100.0, 300.0), (800.0, 120.0))
    with pytest.raises(CalibrationError, match="do not cross between"):
        calibrate_cross(
            (100.0, 300.0), (800.0, 300.0), (500.0, 300.0), (500.0, 700.0)
        )


def test_invalid_image_size_is_rejected():
    with pytest.raises(CalibrationError):
        calibrate_cross(
            (100.0, 300.0),
            (800.0, 300.0),
            (500.0, 100.0),
            (500.0, 700.0),
            image_size=(0, 900),
        )
    with pytest.raises(CalibrationError):
        calibrate_cross(
            (100.0, 300.0),
            (800.0, 300.0),
            (500.0, 100.0),
            (500.0, 700.0),
            image_size=("wide", 900),
        )
