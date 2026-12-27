"""Automatic bright-red laser-cross detection tests."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from lasercal.core import calibrate_cross
from lasercal.detection import CrossDetectionError, detect_laser_cross
from lasercal.io import load_image
from tests.helpers import (
    LENGTH1_CM,
    LENGTH2_CM,
    TEST_SEGMENTS,
    create_synthetic_scene,
)


def _distance(a, b) -> float:
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def _endpoint_error(detected, expected_start, expected_end) -> float:
    direct = max(_distance(detected.start, expected_start), _distance(detected.end, expected_end))
    reverse = max(_distance(detected.start, expected_end), _distance(detected.end, expected_start))
    return min(direct, reverse)


def _assert_scene_calibration_accurate(result, scene, tolerance_px: float = 4.0) -> None:
    assert result.confidence > 0.65
    assert result.warnings == ()
    direct_error = max(
        _endpoint_error(result.line1, scene["line1_px"][0], scene["line1_px"][1]),
        _endpoint_error(result.line2, scene["line2_px"][0], scene["line2_px"][1]),
    )
    swapped_error = max(
        _endpoint_error(result.line1, scene["line2_px"][0], scene["line2_px"][1]),
        _endpoint_error(result.line2, scene["line1_px"][0], scene["line1_px"][1]),
    )
    assert min(direct_error, swapped_error) < tolerance_px
    assert _distance(result.intersection, scene["intersection_px"]) < tolerance_px
    if direct_error <= swapped_error:
        length1, length2 = LENGTH1_CM, LENGTH2_CM
    else:
        length1, length2 = LENGTH2_CM, LENGTH1_CM

    model = calibrate_cross(
        result.line1.start,
        result.line1.end,
        result.line2.start,
        result.line2.end,
        length1_cm=length1,
        length2_cm=length2,
        image_size=(scene["width"], scene["height"]),
    )
    for start, end, expected_cm in TEST_SEGMENTS:
        measured = model.measure(scene["to_pixel"](start), scene["to_pixel"](end))
        assert measured.distance_cm == pytest.approx(expected_cm, rel=0.025)


@pytest.mark.parametrize(
    ("angle_deg", "sx", "sy", "shear"),
    [
        (23.0, 7.5, 4.2, 1.3),
        (58.0, 5.0, 8.5, -0.8),
        (-31.0, 6.2, 3.4, 0.6),
        (0.0, 8.0, 3.0, 0.0),
    ],
)
def test_detects_synthetic_laser_cross_across_transforms(
    tmp_path, angle_deg, sx, sy, shear
):
    scene = create_synthetic_scene(
        tmp_path,
        angle_deg=angle_deg,
        sx=sx,
        sy=sy,
        shear=shear,
        filename=f"cross_{angle_deg}_{sx}_{sy}.png",
    )
    result = detect_laser_cross(scene["image"])

    # REF1 is the shallower line (left-to-right); REF2 is steeper (top-to-bottom).
    assert result.line1.start[0] <= result.line1.end[0]
    assert result.line2.start[1] <= result.line2.end[1]
    _assert_scene_calibration_accurate(result, scene)


def test_detects_cluttered_compressed_red_cross(tmp_path):
    scene = create_synthetic_scene(tmp_path)
    image = scene["image"].copy()
    height, width = image.shape[:2]
    rng = np.random.default_rng(7)

    # Non-red markings and small red distractors must not derail detection.
    cv2.line(image, (15, height - 25), (width - 20, height - 35), (90, 220, 90), 3)
    cv2.line(image, (20, height - 55), (width - 25, height - 30), (230, 150, 40), 4)
    cv2.circle(image, (42, 42), 16, (55, 55, 210), -1, cv2.LINE_AA)
    cv2.rectangle(image, (width - 75, 25), (width - 25, 65), (55, 55, 210), 2)
    cv2.line(image, (25, height - 75), (120, height - 50), (70, 70, 220), 4)
    noise = rng.normal(0.0, 4.0, image.shape)
    image = np.clip(image.astype(float) + noise, 0, 255).astype(np.uint8)

    jpeg_path = tmp_path / "cluttered_cross.jpg"
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    assert ok
    encoded.tofile(str(jpeg_path))
    loaded = load_image(jpeg_path)

    result = detect_laser_cross(loaded)
    _assert_scene_calibration_accurate(result, scene, tolerance_px=5.0)


def test_detects_small_gaps_in_both_red_lines(tmp_path):
    scene = create_synthetic_scene(tmp_path)
    image = scene["image"].copy()
    to_pixel = scene["to_pixel"]

    # Occlude a short stretch away from the intersection on each line.
    hole1 = to_pixel(np.array([26.0, 0.0]))
    hole2 = to_pixel(np.array([12.0, -10.0]))
    cv2.circle(image, (int(round(hole1[0])), int(round(hole1[1]))), 7, (28, 28, 28), -1)
    cv2.circle(image, (int(round(hole2[0])), int(round(hole2[1]))), 7, (28, 28, 28), -1)

    result = detect_laser_cross(image)
    _assert_scene_calibration_accurate(result, scene, tolerance_px=5.0)


def test_detects_cross_in_large_downscaled_image(tmp_path):
    scene = create_synthetic_scene(tmp_path)
    image = cv2.resize(scene["image"], None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    height, width = image.shape[:2]
    assert max(height, width) > 1400

    result = detect_laser_cross(image)
    assert result.confidence > 0.65
    assert _endpoint_error(
        result.line1, scene["line1_px"][0] * 2.0, scene["line1_px"][1] * 2.0
    ) < 8.0
    assert _endpoint_error(
        result.line2, scene["line2_px"][0] * 2.0, scene["line2_px"][1] * 2.0
    ) < 8.0

    model = calibrate_cross(
        result.line1.start,
        result.line1.end,
        result.line2.start,
        result.line2.end,
        length1_cm=LENGTH1_CM,
        length2_cm=LENGTH2_CM,
        image_size=(width, height),
    )
    for start, end, expected_cm in TEST_SEGMENTS:
        measured = model.measure(
            scene["to_pixel"](start) * 2.0, scene["to_pixel"](end) * 2.0
        )
        assert measured.distance_cm == pytest.approx(expected_cm, rel=0.03)


def _red_line(image, p1, p2, thickness=4):
    cv2.line(image, p1, p2, (80, 80, 255), thickness, cv2.LINE_AA)


def test_non_red_cross_is_not_detected():
    image = np.full((400, 500, 3), 30, dtype=np.uint8)
    cv2.line(image, (70, 70), (430, 330), (80, 220, 80), 5, cv2.LINE_AA)
    cv2.line(image, (430, 70), (70, 330), (220, 120, 60), 5, cv2.LINE_AA)
    with pytest.raises(CrossDetectionError):
        detect_laser_cross(image)


@pytest.mark.parametrize(
    "kind",
    [
        "blank",
        "single-line",
        "parallel-lines",
        "corner-only",
        "filled-rectangle",
        "filled-circle",
        "circle-outline",
        "rectangle-outline",
        "tiny-cross",
        "near-parallel-cross",
    ],
)
def test_invalid_or_ambiguous_red_shapes_are_rejected(kind):
    image = np.full((400, 500, 3), 30, dtype=np.uint8)
    if kind == "single-line":
        _red_line(image, (50, 200), (450, 200))
    elif kind == "parallel-lines":
        _red_line(image, (60, 120), (440, 120))
        _red_line(image, (60, 280), (440, 280))
    elif kind == "corner-only":
        _red_line(image, (80, 100), (250, 200))
        _red_line(image, (250, 200), (420, 100))
    elif kind == "filled-rectangle":
        cv2.rectangle(image, (100, 100), (400, 300), (80, 80, 255), -1)
    elif kind == "filled-circle":
        cv2.circle(image, (250, 200), 60, (80, 80, 255), -1, cv2.LINE_AA)
    elif kind == "circle-outline":
        cv2.circle(image, (250, 200), 60, (80, 80, 255), 4, cv2.LINE_AA)
    elif kind == "rectangle-outline":
        cv2.rectangle(image, (60, 120), (440, 280), (80, 80, 255), 4)
    elif kind == "tiny-cross":
        _red_line(image, (220, 180), (280, 180))
        _red_line(image, (250, 150), (250, 210))
    elif kind == "near-parallel-cross":
        _red_line(image, (100, 200), (400, 200))
        _red_line(image, (100, 200), (400, 245))

    with pytest.raises(CrossDetectionError):
        detect_laser_cross(image)


def test_too_small_and_invalid_inputs_are_rejected():
    with pytest.raises(CrossDetectionError):
        detect_laser_cross(np.zeros((10, 10, 3), dtype=np.uint8))
    with pytest.raises(CrossDetectionError):
        detect_laser_cross(np.zeros((100, 100, 3), dtype=np.float32))
    with pytest.raises(CrossDetectionError):
        detect_laser_cross(None)
