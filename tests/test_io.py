"""Persistence, annotation and synthetic-image accuracy tests."""

from __future__ import annotations

import csv
import json
import math

import cv2
import numpy as np
import pytest

from lasercal.annotation import render_annotated_image
from lasercal.core import calibrate_cross
from lasercal.io import (
    CSV_HEADER,
    CalibrationDataError,
    ImageIOError,
    calibration_from_dict,
    calibration_to_dict,
    load_calibration,
    load_image,
    save_calibration,
    save_image,
    write_measurements_csv,
)
from lasercal.theme import CAL_LINE1_RGB, MEASUREMENT_RGB, rgb_to_bgr
from tests.helpers import (
    LENGTH1_CM,
    LENGTH2_CM,
    TEST_SEGMENTS,
    create_synthetic_scene,
)


def _model_from_scene(scene):
    l1a, l1b = scene["line1_px"]
    l2a, l2b = scene["line2_px"]
    return calibrate_cross(
        l1a,
        l1b,
        l2a,
        l2b,
        length1_cm=LENGTH1_CM,
        length2_cm=LENGTH2_CM,
        image_size=(scene["width"], scene["height"]),
    )


def _pixel_at(image, scene, world_point):
    px = scene["to_pixel"](np.asarray(world_point, dtype=float))
    x, y = int(round(px[0])), int(round(px[1]))
    return image[y, x]


def test_synthetic_image_scene_measures_known_dimensions(tmp_path):
    scene = create_synthetic_scene(tmp_path)
    image = load_image(scene["image_path"])
    assert image.shape == (scene["height"], scene["width"], 3)
    assert np.array_equal(image, scene["image"])

    model = _model_from_scene(scene)
    measurements = []
    for start, end, expected_cm in TEST_SEGMENTS:
        result = model.measure(scene["to_pixel"](start), scene["to_pixel"](end))
        assert result.distance_cm == pytest.approx(expected_cm, rel=1e-9, abs=1e-9)
        measurements.append(result)

    annotated = render_annotated_image(image, model, measurements)
    assert annotated.shape == image.shape
    assert annotated.dtype == np.uint8
    assert not np.array_equal(annotated, image)
    changed = np.any(annotated != image, axis=2)
    assert int(changed.sum()) > 1000

    # A reference-line overlay and a measurement overlay were actually drawn
    # with their colour-coded colours.
    ref1_sample = _pixel_at(annotated, scene, np.array([32.5, 0.0]))
    assert np.allclose(ref1_sample, rgb_to_bgr(CAL_LINE1_RGB), atol=8)
    start, end, _ = TEST_SEGMENTS[0]
    sample_world = (start + end) / 2.0
    sample_world = sample_world + np.array([0.0, 0.0])
    meas_sample = _pixel_at(annotated, scene, sample_world)
    assert np.allclose(meas_sample, rgb_to_bgr(MEASUREMENT_RGB), atol=8)

    annotated_path = tmp_path / "annotated.png"
    save_image(annotated_path, annotated)
    reloaded = load_image(annotated_path)
    assert reloaded.shape == image.shape
    assert np.array_equal(reloaded, annotated)


def test_calibration_json_roundtrip_and_schema(tmp_path):
    scene = create_synthetic_scene(tmp_path)
    model = _model_from_scene(scene)
    path = tmp_path / "calibration.json"
    save_calibration(path, model, image_filename=str(scene["image_path"]))

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["application"] == "LaserCal"
    assert payload["schema_version"] == 1
    assert payload["image"] == {
        "width": scene["width"],
        "height": scene["height"],
        "filename": "synthetic_scene.png",
    }
    assert payload["reference_lines"]["line1"]["length_cm"] == pytest.approx(65.0)
    assert payload["reference_lines"]["line2"]["length_cm"] == pytest.approx(55.0)
    assert payload["affine_px_to_cm"] == [list(row) for row in model.affine]

    loaded = load_calibration(path, image_size=(scene["width"], scene["height"]))
    assert loaded.line1_start == pytest.approx(model.line1_start)
    assert loaded.line1_end == pytest.approx(model.line1_end)
    assert loaded.line2_start == pytest.approx(model.line2_start)
    assert loaded.line2_end == pytest.approx(model.line2_end)
    assert loaded.length1_cm == pytest.approx(65.0)
    assert loaded.length2_cm == pytest.approx(55.0)
    assert np.allclose(loaded.affine_matrix, model.affine_matrix)

    loaded_without_size = load_calibration(path)
    assert loaded_without_size.image_width == scene["width"]

    for start, end, expected_cm in TEST_SEGMENTS[:3]:
        assert loaded.measure(scene["to_pixel"](start), scene["to_pixel"](end)).distance_cm == (
            pytest.approx(expected_cm, rel=1e-9, abs=1e-9)
        )


def test_calibration_dimension_mismatch_is_rejected(tmp_path):
    scene = create_synthetic_scene(tmp_path)
    model = _model_from_scene(scene)
    path = tmp_path / "calibration.json"
    save_calibration(path, model)
    with pytest.raises(CalibrationDataError, match="do not match"):
        load_calibration(path, image_size=(scene["width"] + 1, scene["height"]))
    with pytest.raises(CalibrationDataError, match="do not match"):
        load_calibration(path, image_size=(scene["width"], scene["height"] + 5))


def test_calibration_file_tampering_and_bad_documents_are_rejected(tmp_path):
    scene = create_synthetic_scene(tmp_path)
    model = _model_from_scene(scene)
    payload = calibration_to_dict(model)

    tampered = json.loads(json.dumps(payload))
    tampered["affine_px_to_cm"][0][0] += 1.0
    with pytest.raises(CalibrationDataError, match="inconsistent"):
        calibration_from_dict(tampered)

    wrong_app = json.loads(json.dumps(payload))
    wrong_app["application"] = "SomethingElse"
    with pytest.raises(CalibrationDataError, match="not a LaserCal"):
        calibration_from_dict(wrong_app)

    wrong_version = json.loads(json.dumps(payload))
    wrong_version["schema_version"] = 999
    with pytest.raises(CalibrationDataError, match="Unsupported"):
        calibration_from_dict(wrong_version)

    missing_lines = json.loads(json.dumps(payload))
    del missing_lines["reference_lines"]
    with pytest.raises(CalibrationDataError):
        calibration_from_dict(missing_lines)

    bad_points = json.loads(json.dumps(payload))
    bad_points["reference_lines"]["line1"]["start_px"] = [-5.0, 10.0]
    with pytest.raises(CalibrationDataError, match="Invalid calibration data"):
        calibration_from_dict(bad_points)

    zero_length = json.loads(json.dumps(payload))
    zero_length["reference_lines"]["line1"]["length_cm"] = 0.0
    with pytest.raises(CalibrationDataError, match="Invalid calibration data"):
        calibration_from_dict(zero_length)

    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(CalibrationDataError, match="not valid JSON"):
        load_calibration(bad_json)

    with pytest.raises(CalibrationDataError, match="not found"):
        load_calibration(tmp_path / "missing.json")


def test_csv_export_has_expected_rows_and_precision(tmp_path):
    scene = create_synthetic_scene(tmp_path)
    model = _model_from_scene(scene)
    measurements = [
        model.measure(scene["to_pixel"](start), scene["to_pixel"](end))
        for start, end, _ in TEST_SEGMENTS[:2]
    ]
    path = tmp_path / "measurements.csv"
    write_measurements_csv(path, measurements)

    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == CSV_HEADER
    assert len(rows) == 3
    first = rows[1]
    assert int(first[0]) == 1
    assert float(first[1]) == pytest.approx(measurements[0].start[0], abs=0.001)
    assert float(first[2]) == pytest.approx(measurements[0].start[1], abs=0.001)
    assert float(first[3]) == pytest.approx(measurements[0].end[0], abs=0.001)
    assert float(first[4]) == pytest.approx(measurements[0].end[1], abs=0.001)
    assert float(first[5]) == pytest.approx(20.0, abs=0.001)
    assert float(first[6]) == pytest.approx(200.0, abs=0.001)
    assert float(rows[2][5]) == pytest.approx(math.hypot(20.0, 20.0), abs=0.001)

    empty_path = tmp_path / "empty.csv"
    write_measurements_csv(empty_path, [])
    with empty_path.open("r", encoding="utf-8-sig", newline="") as handle:
        empty_rows = list(csv.reader(handle))
    assert empty_rows == [CSV_HEADER]


def test_unicode_image_paths_and_image_errors(tmp_path):
    image = np.zeros((120, 200, 3), dtype=np.uint8)
    image[:, :] = (20, 80, 160)
    cv2.line(image, (10, 10), (180, 100), (255, 255, 255), 2)
    unicode_dir = tmp_path / "imágenes_测试"
    unicode_dir.mkdir()
    path = unicode_dir / "captura_ñ.png"
    save_image(path, image)
    assert path.is_file()
    loaded = load_image(path)
    assert np.array_equal(loaded, image)

    jpg_path = unicode_dir / "captura_ñ.jpg"
    save_image(jpg_path, image)
    assert load_image(jpg_path).shape == image.shape

    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(ImageIOError):
        load_image(empty)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(ImageIOError):
        load_image(bad)
    with pytest.raises(ImageIOError):
        load_image(tmp_path / "missing.png")
    with pytest.raises(ImageIOError):
        save_image(tmp_path / "empty_save.png", np.zeros((0, 0, 3), dtype=np.uint8))


def test_annotated_image_without_calibration_or_measurements():
    image = np.full((300, 400, 3), 35, dtype=np.uint8)
    annotated = render_annotated_image(image)
    assert np.array_equal(annotated, image)
    with pytest.raises(ValueError):
        render_annotated_image(np.zeros((0, 0, 3), dtype=np.uint8))
