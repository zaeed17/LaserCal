"""Headless PySide6 UI tests for LaserCal."""

from __future__ import annotations

import csv
from dataclasses import replace

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

import lasercal.window as window_module
from lasercal.detection import CrossDetectionError
from lasercal.io import load_image, save_image
from lasercal.window import MainWindow
from tests.helpers import LENGTH1_CM, LENGTH2_CM, TEST_SEGMENTS, create_synthetic_scene


@pytest.fixture
def window(qapp):
    win = MainWindow()
    win.resize(1420, 900)
    win.show()
    qapp.processEvents()
    yield win
    win.close()
    qapp.processEvents()


@pytest.fixture
def scene(tmp_path):
    return create_synthetic_scene(tmp_path)


@pytest.fixture
def loaded_scene(window, qapp, scene):
    assert window.load_image_file(str(scene["image_path"]))
    qapp.processEvents()
    return scene


def _click_image(window, qapp, point, button=Qt.MouseButton.LeftButton):
    view = window.view
    view_pos = view.image_to_view((float(point[0]), float(point[1])))
    assert view_pos is not None
    QTest.mouseClick(view.viewport(), button, Qt.KeyboardModifier.NoModifier, view_pos)
    qapp.processEvents()


def _start_manual_empty(window, qapp):
    window.enter_manual_calibration()
    qapp.processEvents()
    if window.calibration_points or window.calibration is not None:
        window.reset_calibration()
        qapp.processEvents()
    assert window.manual_calibration is True
    assert window.calibration_points == []
    assert window.calibration is None
    return window


def _calibrate_by_clicks(window, qapp, scene):
    _start_manual_empty(window, qapp)
    for point in (
        scene["line1_px"][0],
        scene["line1_px"][1],
        scene["line2_px"][0],
        scene["line2_px"][1],
    ):
        _click_image(window, qapp, point)
    assert window.calibration is not None
    return window.calibration


def _measure_pair(window, qapp, scene, index=0):
    start, end, _ = TEST_SEGMENTS[index]
    _click_image(window, qapp, scene["to_pixel"](start))
    _click_image(window, qapp, scene["to_pixel"](end))
    return window.measurements[-1]


def test_initial_state(window):
    assert window.mode == "calibration"
    assert window.length1_spin.value() == 65.0
    assert window.length2_spin.value() == 65.0
    assert window.length1_spin.decimals() == 3
    assert window.length1_spin.minimum() > 0.0
    assert window.cal_status_label.text() == "Status: No image loaded"
    assert not window.act_save_cal.isEnabled()
    assert not window.act_export_image.isEnabled()
    assert not window.act_export_csv.isEnabled()


def test_full_calibration_and_measurement_workflow(window, qapp, loaded_scene):
    scene = loaded_scene
    assert window.mode == "calibration"
    assert window.image_bgr.shape == (scene["height"], scene["width"], 3)
    assert window.view.image_size == (scene["width"], scene["height"])
    assert window.length1_spin.value() == 65.0
    assert window.length2_spin.value() == 65.0

    # Loading the synthetic bright-red cross detects and calibrates it automatically.
    assert window.manual_calibration is False
    assert window.detected_cross is not None
    assert window.detected_cross.confidence > 0.65
    assert window.detected_cross.warnings == ()
    assert window.calibration is not None
    assert len(window.calibration_points) == 4
    assert window.cal_status_label.text().startswith("Status: Calibrated (automatic detection)")
    assert window.manual_btn.isEnabled()
    assert not window.cal_undo_btn.isEnabled()
    assert not window.cal_reset_btn.isEnabled()
    assert window.detect_btn.isEnabled()
    details = window.cal_details.toPlainText()
    assert "Detection: automatic" in details
    assert "Affine matrix (px -> cm)" in details
    assert "not assumed to be a midpoint" in details.lower() or "split at intersection" in details
    assert "perspective" in details.lower()
    assert window.act_save_cal.isEnabled()
    assert window.act_export_image.isEnabled()
    assert not window.act_export_csv.isEnabled()
    assert "automatically" in window.cal_instruction_label.text().lower()

    targets = [
        scene["line1_px"][0],
        scene["line1_px"][1],
        scene["line2_px"][0],
        scene["line2_px"][1],
    ]
    for selected, target in zip(window.calibration_points, targets):
        assert selected[0] == pytest.approx(float(target[0]), abs=3.0)
        assert selected[1] == pytest.approx(float(target[1]), abs=3.0)

    # In automatic mode calibration clicks must not alter the detected points.
    original_points = list(window.calibration_points)
    _click_image(window, qapp, (10.0, 10.0))
    assert window.calibration_points == original_points
    assert "detected automatically" in window.statusBar().currentMessage().lower()

    calibration = window.calibration
    assert calibration is not None
    assert calibration.length1_cm == pytest.approx(65.0)
    assert calibration.length2_cm == pytest.approx(65.0)

    # Reference lengths are editable and recompute the calibration live.
    window.length1_spin.setValue(50.0)
    qapp.processEvents()
    assert window.calibration is not None
    assert window.calibration.length1_cm == pytest.approx(50.0)
    assert window.calibration.length2_cm == pytest.approx(65.0)
    window.length1_spin.setValue(65.0)
    qapp.processEvents()
    assert window.calibration is not None
    assert window.calibration.length1_cm == pytest.approx(65.0)

    # The second reference line has an independent real length.
    window.length2_spin.setValue(LENGTH2_CM)
    qapp.processEvents()
    assert window.calibration is not None
    assert window.calibration.length1_cm == pytest.approx(LENGTH1_CM)
    assert window.calibration.length2_cm == pytest.approx(LENGTH2_CM)

    # With both real reference lengths entered, known scene segments are accurate.
    for start, end, expected_cm in TEST_SEGMENTS:
        result = window.calibration.measure(scene["to_pixel"](start), scene["to_pixel"](end))
        assert result.distance_cm == pytest.approx(expected_cm, rel=0.03)

    window.tabs.setCurrentIndex(1)
    qapp.processEvents()
    assert window.mode == "measurement"
    assert "Measurement mode" in window.meas_instruction_label.text()

    start, end, _ = TEST_SEGMENTS[0]
    _click_image(window, qapp, scene["to_pixel"](start))
    assert window.pending_measurement_point is not None
    assert "SECOND" in window.meas_instruction_label.text()
    _click_image(window, qapp, scene["to_pixel"](end))
    assert window.pending_measurement_point is None
    assert len(window.measurements) == 1
    assert window.measurement_list.count() == 1
    assert window.measurement_list.item(0).text().startswith("M1:")
    assert "cm" in window.measurement_list.item(0).text()
    assert "mm" in window.measurement_list.item(0).text()
    assert window.measurement_summary_label.text() == "1 measurement"
    assert window.measurements[0].distance_cm == pytest.approx(20.0, rel=0.03)
    assert window.measurements[0].distance_mm == pytest.approx(
        window.measurements[0].distance_cm * 10.0, rel=1e-12
    )
    first = window.measurements[0]
    assert first.start[0] == pytest.approx(float(scene["to_pixel"](start)[0]), abs=1.5)
    assert first.end[1] == pytest.approx(float(scene["to_pixel"](end)[1]), abs=1.5)
    assert "M1:" in window.statusBar().currentMessage()
    assert window.act_export_csv.isEnabled()
    overlays_with_one = len(window.view._overlay_items)

    _measure_pair(window, qapp, scene, index=1)
    assert len(window.measurements) == 2
    assert window.measurement_list.count() == 2
    assert window.measurement_summary_label.text() == "2 measurements"
    assert len(window.view._overlay_items) > overlays_with_one
    assert window.measurements[1].distance_cm == pytest.approx(28.284, rel=0.03)

    # Undo removes the last measurement.
    window.undo_measurement_btn.click()
    qapp.processEvents()
    assert len(window.measurements) == 1
    assert window.measurement_list.count() == 1

    # Select row 0 then delete it.
    window.measurement_list.setCurrentRow(0)
    qapp.processEvents()
    assert window.delete_measurement_btn.isEnabled()
    window.delete_measurement_btn.click()
    qapp.processEvents()
    assert window.measurements == []
    assert window.measurement_list.count() == 0
    assert not window.act_export_csv.isEnabled()

    # Pending measurement can be cancelled with Escape.
    _click_image(window, qapp, scene["to_pixel"](start))
    assert window.pending_measurement_point is not None
    QTest.keyClick(window, Qt.Key.Key_Escape)
    qapp.processEvents()
    assert window.pending_measurement_point is None

    # Multiple measurements then Clear All.
    _measure_pair(window, qapp, scene, index=0)
    _measure_pair(window, qapp, scene, index=1)
    assert len(window.measurements) == 2
    window.clear_measurements_btn.click()
    qapp.processEvents()
    assert window.measurements == []
    assert window.measurement_list.count() == 0

    # Undo measurement with a pending first point cancels the pending point.
    _click_image(window, qapp, scene["to_pixel"](start))
    assert window.pending_measurement_point is not None
    window.undo_measurement_btn.click()
    qapp.processEvents()
    assert window.pending_measurement_point is None
    assert window.measurements == []


def test_zero_measurement_distance_via_clicks(window, qapp, loaded_scene):
    scene = loaded_scene
    assert window.calibration is not None
    window.tabs.setCurrentIndex(1)
    qapp.processEvents()
    point = scene["to_pixel"](np.array([25.0, 15.0]))
    _click_image(window, qapp, point)
    _click_image(window, qapp, point)
    assert len(window.measurements) == 1
    assert window.measurements[0].distance_cm == pytest.approx(0.0, abs=1e-9)


def test_undo_point_and_reset_calibration_clear_measurements(window, qapp, loaded_scene):
    scene = loaded_scene
    _calibrate_by_clicks(window, qapp, scene)
    window.tabs.setCurrentIndex(1)
    qapp.processEvents()
    _measure_pair(window, qapp, scene, 0)
    assert len(window.measurements) == 1

    window.tabs.setCurrentIndex(0)
    qapp.processEvents()
    window.cal_undo_btn.click()
    qapp.processEvents()
    assert len(window.calibration_points) == 3
    assert window.calibration is None
    assert window.measurements == []
    assert window.cal_status_label.text().startswith("Status: Not calibrated")
    assert "3/4" in window.cal_status_label.text()

    window.cal_reset_btn.click()
    qapp.processEvents()
    assert window.calibration_points == []
    assert window.calibration is None
    assert window.cal_status_label.text() == "Status: Not calibrated (0/4 points selected)"
    assert window.measurements == []


def test_invalid_parallel_selection_is_reported_and_recoverable(window, qapp, loaded_scene):
    _start_manual_empty(window, qapp)
    for y in (200.0, 600.0):
        for x in (100.0, 800.0):
            _click_image(window, qapp, (x, y))
    assert len(window.calibration_points) == 4
    assert window.calibration is None
    assert window.cal_status_label.text() == "Status: Invalid reference selection"
    assert "parallel" in window.cal_details.toPlainText().lower()
    assert not window.act_save_cal.isEnabled()
    assert not window.act_export_image.isEnabled()

    window.tabs.setCurrentIndex(1)
    qapp.processEvents()
    _click_image(window, qapp, (300.0, 200.0))
    _click_image(window, qapp, (400.0, 600.0))
    assert window.measurements == []
    assert "Calibration required" in window.statusBar().currentMessage()

    window.tabs.setCurrentIndex(0)
    qapp.processEvents()
    window.cal_undo_btn.click()
    qapp.processEvents()
    assert len(window.calibration_points) == 3
    assert window.calibration is None
    assert window.cal_status_label.text().startswith("Status: Not calibrated")

    _click_image(window, qapp, (700.0, 100.0))
    # Fourth point now selected; the replacement point yields a valid cross.
    assert len(window.calibration_points) == 4
    assert window.calibration is not None
    assert window.cal_status_label.text().startswith("Status: Calibrated")


def test_save_load_calibration_export_image_and_csv(window, qapp, loaded_scene, tmp_path):
    scene = loaded_scene
    assert window.calibration is not None
    window.length2_spin.setValue(LENGTH2_CM)
    qapp.processEvents()
    assert window.calibration is not None
    calibration = window.calibration
    window.tabs.setCurrentIndex(1)
    qapp.processEvents()
    first = _measure_pair(window, qapp, scene, 0)
    second = _measure_pair(window, qapp, scene, 1)
    assert len(window.measurements) == 2

    cal_path = tmp_path / "portable_calibration"
    assert window.save_calibration_file(str(cal_path))
    saved_json = cal_path.with_suffix(".json")
    assert saved_json.is_file()

    window.reset_calibration()
    qapp.processEvents()
    assert window.calibration is None
    assert window.measurements == []

    # Calibration can be loaded against the current image.
    assert window.load_calibration_file(str(saved_json))
    qapp.processEvents()
    assert window.calibration is not None
    assert len(window.calibration_points) == 4
    assert window.calibration.length1_cm == pytest.approx(calibration.length1_cm)
    assert window.calibration.length2_cm == pytest.approx(calibration.length2_cm)
    assert np.allclose(window.calibration.affine_matrix, calibration.affine_matrix)
    assert window.measurements == []
    assert window.cal_status_label.text().startswith("Status: Calibrated")
    assert window.length1_spin.value() == pytest.approx(LENGTH1_CM)
    assert window.length2_spin.value() == pytest.approx(LENGTH2_CM)

    # Re-measure and export CSV.
    window.tabs.setCurrentIndex(1)
    qapp.processEvents()
    first_loaded = _measure_pair(window, qapp, scene, 0)
    second_loaded = _measure_pair(window, qapp, scene, 1)
    csv_path = tmp_path / "exported_measurements"
    assert window.export_csv_file(str(csv_path))
    csv_file = csv_path.with_suffix(".csv")
    assert csv_file.is_file()
    with csv_file.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) == 3
    assert rows[0][0] == "measurement_id"
    assert int(rows[1][0]) == 1
    assert float(rows[1][5]) == pytest.approx(first_loaded.distance_cm, abs=0.001)
    assert float(rows[2][5]) == pytest.approx(second_loaded.distance_cm, abs=0.001)

    image_path = tmp_path / "exported_annotated"
    assert window.export_annotated_image_file(str(image_path))
    image_file = image_path.with_suffix(".png")
    assert image_file.is_file()
    exported = load_image(image_file)
    assert exported.shape == (scene["height"], scene["width"], 3)
    assert not np.array_equal(exported, scene["image"])

    # Loading a new image clears measurements and enters automatic calibration.
    window.length1_spin.setValue(47.0)
    qapp.processEvents()
    assert window.load_image_file(str(scene["image_path"]))
    qapp.processEvents()
    assert window.calibration is not None
    assert window.detected_cross is not None
    assert len(window.calibration_points) == 4
    assert window.manual_calibration is False
    assert window.measurements == []
    assert window.pending_measurement_point is None
    assert window.length1_spin.value() == 65.0
    assert window.length2_spin.value() == 65.0
    assert window.mode == "calibration"


def test_zoom_pan_and_click_coordinates_use_original_pixels(window, qapp, loaded_scene):
    scene = loaded_scene
    view = window.view
    target = scene["to_pixel"](np.array([26.0, 15.0]))

    roundtrip = view.view_to_image(view.image_to_view((float(target[0]), float(target[1]))))
    assert roundtrip is not None
    view_pixel_in_image = 1.0 / float(view.transform().m11())
    assert roundtrip[0] == pytest.approx(float(target[0]), abs=view_pixel_in_image + 1e-6)
    assert roundtrip[1] == pytest.approx(float(target[1]), abs=view_pixel_in_image + 1e-6)

    fit_scale = float(view.transform().m11())
    viewport = view.viewport()
    center = viewport.rect().center()
    QTest.mouseMove(viewport, center)
    qapp.processEvents()
    center_image_before = view.view_to_image(center)

    # Send a real wheel event at the viewport centre to zoom in.
    wheel = QWheelEvent(
        QPointF(center),
        QPointF(viewport.mapToGlobal(center)),
        QPoint(0, 0),
        QPoint(0, 360),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(viewport, wheel)
    qapp.processEvents()
    zoomed_scale = float(view.transform().m11())
    assert zoomed_scale > fit_scale * 1.8
    assert "Zoom:" in window.zoom_status_label.text()
    center_image_after = view.view_to_image(center)
    assert center_image_after[0] == pytest.approx(center_image_before[0], abs=1.5)
    assert center_image_after[1] == pytest.approx(center_image_before[1], abs=1.5)

    # A click while zoomed still reports the original image coordinate.
    captured = []
    view.pointClicked.connect(lambda x, y: captured.append((x, y)))
    target_view = view.image_to_view((float(target[0]), float(target[1])))
    QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, target_view)
    qapp.processEvents()
    assert captured
    assert captured[-1][0] == pytest.approx(float(target[0]), abs=0.8)
    assert captured[-1][1] == pytest.approx(float(target[1]), abs=0.8)

    # Middle-button drag pans via scrollbars without changing the coordinate system.
    hbar = view.horizontalScrollBar()
    vbar = view.verticalScrollBar()
    assert hbar.maximum() > hbar.minimum()
    assert vbar.maximum() > vbar.minimum()
    h_before = hbar.value()
    v_before = vbar.value()
    view_center = viewport.rect().center()
    image_at_center_before = view.view_to_image(view_center)
    QTest.mousePress(
        viewport, Qt.MouseButton.MiddleButton, Qt.KeyboardModifier.NoModifier, view_center
    )
    QTest.mouseMove(viewport, view_center + QPoint(60, 45), delay=10)
    QTest.mouseRelease(
        viewport,
        Qt.MouseButton.MiddleButton,
        Qt.KeyboardModifier.NoModifier,
        view_center + QPoint(60, 45),
    )
    qapp.processEvents()
    assert (hbar.value(), vbar.value()) != (h_before, v_before)
    image_at_center_after = view.view_to_image(view_center)
    assert image_at_center_after != pytest.approx(image_at_center_before, abs=0.1)

    # Clicking the viewport centre after panning returns the new image point there.
    captured.clear()
    QTest.mouseClick(
        viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, view_center
    )
    qapp.processEvents()
    assert captured
    assert captured[-1][0] == pytest.approx(float(image_at_center_after[0]), abs=0.8)
    assert captured[-1][1] == pytest.approx(float(image_at_center_after[1]), abs=0.8)

    # Fit View restores the fit scale and original-centre mapping.
    window.act_fit.trigger()
    qapp.processEvents()
    assert float(view.transform().m11()) == pytest.approx(fit_scale, rel=1e-6)
    restored = view.view_to_image(center)
    assert restored[0] == pytest.approx(center_image_before[0], abs=1.5)
    assert restored[1] == pytest.approx(center_image_before[1], abs=1.5)


def test_clicking_overlays_does_not_intercept_selection(window, qapp, loaded_scene):
    scene = loaded_scene
    assert window.calibration is not None
    window.tabs.setCurrentIndex(1)
    qapp.processEvents()
    _measure_pair(window, qapp, scene, 0)
    # Click exactly on the midpoint where the label sits; it must still register.
    start, end, _ = TEST_SEGMENTS[0]
    midpoint = (scene["to_pixel"](start) + scene["to_pixel"](end)) / 2.0
    _click_image(window, qapp, midpoint)
    assert window.pending_measurement_point is not None
    assert len(window.measurements) == 1


def test_keyboard_delete_removes_selected_measurement(window, qapp, loaded_scene):
    scene = loaded_scene
    assert window.calibration is not None
    window.tabs.setCurrentIndex(1)
    qapp.processEvents()
    _measure_pair(window, qapp, scene, 0)
    _measure_pair(window, qapp, scene, 1)
    assert len(window.measurements) == 2
    window.measurement_list.setCurrentRow(1)
    qapp.processEvents()
    assert window._selected_row == 1
    QTest.keyClick(window, Qt.Key.Key_Delete)
    qapp.processEvents()
    assert len(window.measurements) == 1
    assert window.measurements[0].distance_cm == pytest.approx(20.0, rel=0.03)
    assert window.measurement_list.count() == 1


def test_dialog_wrappers_and_error_paths(window, qapp, loaded_scene, tmp_path, monkeypatch):
    scene = loaded_scene
    warnings = []
    errors = []
    monkeypatch.setattr(window, "_show_warning", lambda title, message: warnings.append((title, message)))
    monkeypatch.setattr(window, "_show_error", lambda title, message: errors.append((title, message)))

    # Direct operations without valid state warn instead of raising.
    window.reset_calibration()
    qapp.processEvents()
    assert window.calibration is None
    assert not window.save_calibration_file(str(tmp_path / "none.json"))
    assert not window.export_annotated_image_file(str(tmp_path / "none.png"))
    assert not window.export_csv_file(str(tmp_path / "none.csv"))
    assert len(warnings) == 3
    assert window.calibration is None

    # Missing image reports an error.
    assert not window.load_image_file(str(tmp_path / "missing.png"))
    assert errors and "not found" in errors[-1][1].lower()

    # Open dialog loads a real image.
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *args, **kwargs: (str(scene["image_path"]), "")),
    )
    window._open_image_dialog()
    qapp.processEvents()
    assert window.image_bgr is not None
    assert window.calibration is not None
    assert window.mode == "calibration"

    # Corrupt calibration JSON reports an error but keeps the image usable.
    bad_json = tmp_path / "bad_calibration.json"
    bad_json.write_text("{}", encoding="utf-8")
    assert not window.load_calibration_file(str(bad_json))
    assert errors and "not a LaserCal" in errors[-1][1]
    assert window.image_bgr is not None
    assert window.calibration is not None

    # Dialog-driven calibration save.
    window.length2_spin.setValue(LENGTH2_CM)
    qapp.processEvents()
    save_target = tmp_path / "dialog_calibration.json"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(save_target), "")),
    )
    window._save_calibration_dialog()
    qapp.processEvents()
    assert save_target.is_file()

    # Dialog-driven calibration load after resetting.
    window.reset_calibration()
    qapp.processEvents()
    assert window.calibration is None
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *args, **kwargs: (str(save_target), "")),
    )
    window._load_calibration_dialog()
    qapp.processEvents()
    assert window.calibration is not None
    assert window.calibration.length2_cm == pytest.approx(LENGTH2_CM)

    # Dialog-driven annotated image export without measurements.
    image_target = tmp_path / "dialog_annotated.png"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(image_target), "")),
    )
    window._export_image_dialog()
    qapp.processEvents()
    assert image_target.is_file()

    # Dialog-driven CSV export after measuring.
    window.tabs.setCurrentIndex(1)
    qapp.processEvents()
    _measure_pair(window, qapp, scene, 0)
    csv_target = tmp_path / "dialog_measurements.csv"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(csv_target), "")),
    )
    window._export_csv_dialog()
    qapp.processEvents()
    assert csv_target.is_file()

    # Opening a new image asks for confirmation; No keeps the state.
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *args, **kwargs: (str(scene["image_path"]), "")),
    )
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.No),
    )
    window._open_image_dialog()
    qapp.processEvents()
    assert window.calibration is not None
    assert len(window.measurements) == 1

    # Yes replaces the image, auto-calibrates it and clears measurements.
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes),
    )
    window._open_image_dialog()
    qapp.processEvents()
    assert window.image_bgr is not None
    assert window.calibration is not None
    assert window.detected_cross is not None
    assert len(window.calibration_points) == 4
    assert window.manual_calibration is False
    assert window.measurements == []

    # Cancelled dialogs are no-ops.
    warning_count = len(warnings)
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *args, **kwargs: ("", "")),
    )
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *args, **kwargs: ("", "")),
    )
    window._open_image_dialog()
    window._load_calibration_dialog()
    window._save_calibration_dialog()
    window._load_calibration_dialog()
    window._export_image_dialog()
    window._export_csv_dialog()
    qapp.processEvents()
    assert window.image_bgr is not None
    assert window.calibration is not None
    # Export CSV without measurements warns; other cancelled dialogs are silent.
    assert len(warnings) == warning_count + 1


def test_failed_detection_falls_back_to_manual_mode(window, qapp, tmp_path):
    image = np.full((420, 560, 3), 35, dtype=np.uint8)
    cv2.line(image, (40, 80), (520, 340), (80, 220, 80), 4, cv2.LINE_AA)
    cv2.line(image, (520, 80), (40, 340), (220, 140, 60), 4, cv2.LINE_AA)
    path = tmp_path / "no_red_cross.png"
    save_image(path, image)

    assert window.load_image_file(str(path))
    qapp.processEvents()
    assert window.image_bgr is not None
    assert window.calibration is None
    assert window.detected_cross is None
    assert window.manual_calibration is True
    assert window.calibration_points == []
    assert window.cal_status_label.text() == "Status: Not calibrated - detection failed"
    assert "Automatic detection failed" in window.cal_details.toPlainText()
    assert "Automatic detection failed" in window.cal_instruction_label.text()
    assert window.detect_btn.isEnabled()
    assert not window.manual_btn.isEnabled()
    assert window.manual_btn.text() == "Manual Mode Active"
    assert not window.cal_undo_btn.isEnabled()
    assert not window.cal_reset_btn.isEnabled()

    # The four-click manual fallback remains fully functional.
    manual_targets = [
        (120.0, 210.0),
        (440.0, 210.0),
        (280.0, 80.0),
        (280.0, 340.0),
    ]
    for point in manual_targets:
        _click_image(window, qapp, point)
    assert len(window.calibration_points) == 4
    assert window.calibration is not None
    assert window.manual_calibration is True
    assert window.cal_status_label.text() == "Status: Calibrated (manual points)"
    assert window.manual_btn.text() == "Manual Mode Active"
    assert window.cal_undo_btn.isEnabled()
    assert window.cal_reset_btn.isEnabled()
    for selected, target in zip(window.calibration_points, manual_targets):
        assert selected[0] == pytest.approx(target[0], abs=1.5)
        assert selected[1] == pytest.approx(target[1], abs=1.5)

    # 320 px horizontal reference represents 65 cm, so 160 px is 32.5 cm.
    window.tabs.setCurrentIndex(1)
    qapp.processEvents()
    _click_image(window, qapp, (200.0, 210.0))
    _click_image(window, qapp, (360.0, 210.0))
    assert len(window.measurements) == 1
    assert window.measurements[0].distance_cm == pytest.approx(32.5, rel=0.02)


def test_manual_button_edits_auto_calibration_and_detect_returns_to_auto(
    window, qapp, loaded_scene
):
    scene = loaded_scene
    assert window.manual_calibration is False
    assert window.calibration is not None
    auto_points = list(window.calibration_points)

    window.manual_btn.click()
    qapp.processEvents()
    assert window.manual_calibration is True
    assert not window.manual_btn.isEnabled()
    assert window.manual_btn.text() == "Manual Mode Active"
    assert window.cal_undo_btn.isEnabled()
    assert window.cal_reset_btn.isEnabled()
    assert window.calibration is not None

    # Undoing a detected point drops the calibration and clears measurements.
    window.cal_undo_btn.click()
    qapp.processEvents()
    assert len(window.calibration_points) == 3
    assert window.calibration is None
    assert window.cal_status_label.text().startswith("Status: Not calibrated (3/4")
    assert window.cal_undo_btn.isEnabled()
    assert window.cal_reset_btn.isEnabled()

    window.cal_reset_btn.click()
    qapp.processEvents()
    assert window.calibration_points == []
    assert window.calibration is None
    assert window.cal_status_label.text() == "Status: Not calibrated (0/4 points selected)"
    assert not window.cal_undo_btn.isEnabled()
    assert not window.cal_reset_btn.isEnabled()

    # Manual clicks rebuild a valid calibration in manual mode.
    for target in (
        scene["line1_px"][0],
        scene["line1_px"][1],
        scene["line2_px"][0],
        scene["line2_px"][1],
    ):
        _click_image(window, qapp, target)
    assert window.manual_calibration is True
    assert window.calibration is not None
    assert window.cal_status_label.text() == "Status: Calibrated (manual points)"
    assert len(window.calibration_points) == 4
    assert window.calibration_points != auto_points

    # Detect Cross replaces manual points and returns to automatic mode.
    window.detect_btn.click()
    qapp.processEvents()
    assert window.manual_calibration is False
    assert window.detected_cross is not None
    assert window.calibration is not None
    assert len(window.calibration_points) == 4
    assert window.calibration_points == auto_points
    assert window.cal_status_label.text().startswith("Status: Calibrated (automatic detection)")
    assert window.manual_btn.isEnabled()
    assert not window.cal_undo_btn.isEnabled()
    assert not window.cal_reset_btn.isEnabled()


def test_failed_redetect_preserves_state_and_successful_redetect_clears_measurements(
    window, qapp, loaded_scene, monkeypatch
):
    scene = loaded_scene
    window.length2_spin.setValue(LENGTH2_CM)
    qapp.processEvents()
    window.tabs.setCurrentIndex(1)
    qapp.processEvents()
    _measure_pair(window, qapp, scene, 0)
    assert len(window.measurements) == 1

    points_before = list(window.calibration_points)
    matrix_before = window.calibration.affine_matrix.copy()
    detected_before = window.detected_cross
    warnings = []
    monkeypatch.setattr(
        window, "_show_warning", lambda title, message: warnings.append((title, message))
    )

    def failing_detector(image):
        raise CrossDetectionError("simulated detection failure")

    real_detector = window_module.detect_laser_cross
    monkeypatch.setattr(window_module, "detect_laser_cross", failing_detector)
    assert window.detect_cross(notify_error=True) is False
    assert warnings and "simulated detection failure" in warnings[-1][1]
    assert window.calibration is not None
    assert np.allclose(window.calibration.affine_matrix, matrix_before)
    assert window.calibration_points == points_before
    assert window.detected_cross is detected_before
    assert window.manual_calibration is False
    assert len(window.measurements) == 1
    assert "existing calibration kept" in window.statusBar().currentMessage()

    # Restoring successful detection replaces the state and clears measurements.
    monkeypatch.setattr(window_module, "detect_laser_cross", real_detector)
    assert window.detect_cross(notify_error=False) is True
    assert window.calibration is not None
    assert window.detected_cross is not None
    assert window.manual_calibration is False
    assert len(window.calibration_points) == 4
    assert window.measurements == []
    assert window.measurement_list.count() == 0
    assert window.cal_status_label.text().startswith("Status: Calibrated (automatic detection)")


def test_low_confidence_detection_warns_user(window, qapp, loaded_scene, monkeypatch):
    actual = window.detected_cross
    assert actual is not None
    warning = (
        "Low automatic detection confidence (0.51). "
        "Verify the red and green overlays or use Edit Points Manually."
    )
    warned = replace(actual, confidence=0.51, warnings=(warning,))
    monkeypatch.setattr(window_module, "detect_laser_cross", lambda image: warned)
    assert window.detect_cross()
    assert window.calibration is not None
    assert window.detected_cross is warned
    assert window.manual_calibration is False
    assert window.cal_status_label.text() == "Status: Calibrated (verify automatic detection)"
    details = window.cal_details.toPlainText()
    assert "WARNING: Low automatic detection confidence" in details
    assert "Detection: automatic (confidence 0.51)" in details
    assert "verify" in window.cal_instruction_label.text().lower()
    assert "verify the overlay" in window.statusBar().currentMessage().lower()
