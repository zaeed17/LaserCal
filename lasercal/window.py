"""Main LaserCal window."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QColor, QFont, QImage, QKeySequence
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from .annotation import render_annotated_image
from .core import (
    DEFAULT_LINE_LENGTH_CM,
    CalibrationError,
    CalibrationModel,
    Measurement,
    calibrate_cross,
)
from .detection import (
    CrossDetectionError,
    DetectedCross,
    detect_laser_cross,
)
from .graphics import ImageView, perpendicular_offset
from .io import (
    CalibrationDataError,
    ImageIOError,
    load_calibration,
    load_image,
    save_calibration,
    save_image,
    write_measurements_csv,
)
from .theme import (
    CAL_LINE1_RGB,
    CAL_LINE2_RGB,
    INTERSECTION_RGB,
    MEASUREMENT_PENDING_RGB,
    MEASUREMENT_RGB,
)

IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;All Files (*)"
JSON_FILTER = "Calibration JSON (*.json);;All Files (*)"
CSV_FILTER = "CSV files (*.csv);;All Files (*)"
EXPORT_IMAGE_FILTER = "PNG image (*.png);;JPEG image (*.jpg *.jpeg);;All Files (*)"


class MainWindow(QMainWindow):
    """Coordinates calibration, measurement, persistence and export."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("LaserCal - Laser Cross Image Calibration")
        self.resize(1420, 900)
        self.setMinimumSize(1040, 660)

        self.image_bgr: np.ndarray | None = None
        self.image_path: str | None = None
        self.calibration_points: list[tuple[float, float]] = []
        self.calibration: CalibrationModel | None = None
        self.manual_calibration = False
        self.detected_cross: DetectedCross | None = None
        self._detection_error: str | None = None
        self._last_calibration_error: str | None = None
        self._measurement_pixels: list[tuple[tuple[float, float], tuple[float, float]]] = []
        self.pending_measurement_point: tuple[float, float] | None = None
        self.measurements: list[Measurement] = []
        self._selected_row = -1
        self._last_dir = str(Path.cwd())

        self._build_ui()
        self._build_actions()
        self._connect_signals()
        self._refresh_all()

    @property
    def mode(self) -> str:
        return "measurement" if self.tabs.currentIndex() == 1 else "calibration"

    def _build_ui(self) -> None:
        central = QWidget(self)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        left = QWidget(self)
        left.setFixedWidth(400)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(8)

        self.image_info_label = QLabel("No image loaded")
        self.image_info_label.setWordWrap(True)
        self.image_info_label.setStyleSheet(
            "QLabel { color: #d8dee9; font-weight: bold; padding: 4px 2px; }"
        )
        left_layout.addWidget(self.image_info_label)

        self.tabs = QTabWidget(self)
        left_layout.addWidget(self.tabs, 1)

        calibration_tab = QWidget(self)
        cal_layout = QVBoxLayout(calibration_tab)
        cal_layout.setContentsMargins(8, 10, 8, 8)
        cal_layout.setSpacing(8)

        self.cal_instruction_label = QLabel("")
        self.cal_instruction_label.setWordWrap(True)
        self.cal_instruction_label.setStyleSheet("QLabel { color: #ffd166; }")
        cal_layout.addWidget(self.cal_instruction_label)

        length_form = QFormLayout()
        length_form.setContentsMargins(0, 4, 0, 4)
        length_form.setSpacing(6)
        self.length1_spin = self._make_length_spin()
        self.length2_spin = self._make_length_spin()
        length_form.addRow("Laser line 1 length:", self.length1_spin)
        length_form.addRow("Laser line 2 length:", self.length2_spin)
        cal_layout.addLayout(length_form)

        detect_buttons = QHBoxLayout()
        self.detect_btn = QPushButton("Detect Cross")
        self.manual_btn = QPushButton("Edit Points Manually")
        detect_buttons.addWidget(self.detect_btn)
        detect_buttons.addWidget(self.manual_btn)
        cal_layout.addLayout(detect_buttons)

        cal_buttons = QHBoxLayout()
        self.cal_undo_btn = QPushButton("Undo Point")
        self.cal_reset_btn = QPushButton("Reset Calibration")
        cal_buttons.addWidget(self.cal_undo_btn)
        cal_buttons.addWidget(self.cal_reset_btn)
        cal_layout.addLayout(cal_buttons)

        self.cal_status_label = QLabel("")
        self.cal_status_label.setWordWrap(True)
        self.cal_status_label.setStyleSheet("QLabel { font-weight: bold; }")
        cal_layout.addWidget(self.cal_status_label)

        self.cal_details = QPlainTextEdit()
        self.cal_details.setReadOnly(True)
        self.cal_details.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.cal_details.setFont(QFont("Consolas", 9))
        self.cal_details.setMinimumHeight(280)
        cal_layout.addWidget(self.cal_details, 1)

        note = QLabel(
            "Affine planar calibration assumes the laser cross is perpendicular "
            "and all measured objects lie on the same flat plane as the cross. "
            "It corrects directional scale, skew and in-plane rotation. Two "
            "intersecting lines do not guarantee full perspective correction; "
            "perspective distortion is not removed."
        )
        note.setWordWrap(True)
        note.setStyleSheet("QLabel { color: #9aa4b2; font-size: 11px; }")
        cal_layout.addWidget(note)

        measurement_tab = QWidget(self)
        meas_layout = QVBoxLayout(measurement_tab)
        meas_layout.setContentsMargins(8, 10, 8, 8)
        meas_layout.setSpacing(8)

        self.meas_instruction_label = QLabel("")
        self.meas_instruction_label.setWordWrap(True)
        self.meas_instruction_label.setStyleSheet("QLabel { color: #ffd166; }")
        meas_layout.addWidget(self.meas_instruction_label)

        meas_buttons = QHBoxLayout()
        self.undo_measurement_btn = QPushButton("Undo")
        self.delete_measurement_btn = QPushButton("Delete Selected")
        self.clear_measurements_btn = QPushButton("Clear All")
        meas_buttons.addWidget(self.undo_measurement_btn)
        meas_buttons.addWidget(self.delete_measurement_btn)
        meas_buttons.addWidget(self.clear_measurements_btn)
        meas_layout.addLayout(meas_buttons)

        self.measurement_list = QListWidget()
        self.measurement_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.measurement_list.setAlternatingRowColors(True)
        self.measurement_list.setFont(QFont("Consolas", 10))
        meas_layout.addWidget(self.measurement_list, 1)

        self.measurement_summary_label = QLabel("0 measurements")
        self.measurement_summary_label.setStyleSheet("QLabel { color: #9aa4b2; }")
        meas_layout.addWidget(self.measurement_summary_label)

        self.tabs.addTab(calibration_tab, "Calibration")
        self.tabs.addTab(measurement_tab, "Measurement")

        self.view = ImageView(self)

        root.addWidget(left)
        root.addWidget(self.view, 1)
        self.setCentralWidget(central)

        self.cursor_status_label = QLabel("x: --   y: -- px")
        self.zoom_status_label = QLabel("Zoom: --")
        self.statusBar().addPermanentWidget(self.cursor_status_label)
        self.statusBar().addPermanentWidget(self.zoom_status_label)
        self.statusBar().showMessage("Open an image to begin.", 8000)

    def _make_length_spin(self) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(3)
        spin.setRange(0.001, 1_000_000_000.0)
        spin.setSingleStep(1.0)
        spin.setValue(DEFAULT_LINE_LENGTH_CM)
        spin.setSuffix(" cm")
        spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        spin.setMinimumWidth(130)
        return spin

    def _build_actions(self) -> None:
        toolbar = QToolBar("Main", self)
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.addToolBar(toolbar)

        file_menu = self.menuBar().addMenu("&File")
        view_menu = self.menuBar().addMenu("&View")

        self.act_open = QAction("Open Image", self)
        self.act_open.setShortcut(QKeySequence("Ctrl+O"))
        self.act_open.triggered.connect(self._open_image_dialog)

        self.act_load_cal = QAction("Load Calibration", self)
        self.act_load_cal.setShortcut(QKeySequence("Ctrl+L"))
        self.act_load_cal.triggered.connect(self._load_calibration_dialog)

        self.act_save_cal = QAction("Save Calibration", self)
        self.act_save_cal.setShortcut(QKeySequence("Ctrl+S"))
        self.act_save_cal.triggered.connect(self._save_calibration_dialog)

        self.act_export_image = QAction("Export Annotated Image", self)
        self.act_export_image.setShortcut(QKeySequence("Ctrl+E"))
        self.act_export_image.triggered.connect(self._export_image_dialog)

        self.act_export_csv = QAction("Export CSV", self)
        self.act_export_csv.setShortcut(QKeySequence("Ctrl+Shift+E"))
        self.act_export_csv.triggered.connect(self._export_csv_dialog)

        self.act_fit = QAction("Fit View", self)
        self.act_fit.setShortcut(QKeySequence("F"))
        self.act_fit.triggered.connect(self.view.fit_to_window)

        for action in (
            self.act_open,
            self.act_load_cal,
            self.act_save_cal,
            self.act_export_image,
            self.act_export_csv,
        ):
            file_menu.addAction(action)
        file_menu.addSeparator()
        file_menu.addAction(self.act_fit)
        toolbar.addAction(self.act_open)
        toolbar.addSeparator()
        toolbar.addAction(self.act_load_cal)
        toolbar.addAction(self.act_save_cal)
        toolbar.addSeparator()
        toolbar.addAction(self.act_export_image)
        toolbar.addAction(self.act_export_csv)
        toolbar.addSeparator()
        toolbar.addAction(self.act_fit)
        view_menu.addAction(self.act_fit)

    def _connect_signals(self) -> None:
        self.view.pointClicked.connect(self._on_image_clicked)
        self.view.cursorMoved.connect(self._on_cursor_moved)
        self.view.zoomChanged.connect(self._on_zoom_changed)
        self.tabs.currentChanged.connect(self._on_mode_changed)
        self.length1_spin.valueChanged.connect(self._on_reference_length_changed)
        self.length2_spin.valueChanged.connect(self._on_reference_length_changed)
        self.detect_btn.clicked.connect(self._on_detect_cross_clicked)
        self.manual_btn.clicked.connect(self.enter_manual_calibration)
        self.cal_undo_btn.clicked.connect(self.undo_calibration_point)
        self.cal_reset_btn.clicked.connect(self.reset_calibration)
        self.undo_measurement_btn.clicked.connect(self.undo_measurement)
        self.delete_measurement_btn.clicked.connect(self.delete_selected_measurement)
        self.clear_measurements_btn.clicked.connect(self.clear_measurements)
        self.measurement_list.itemSelectionChanged.connect(self._on_measurement_selected)

    # ------------------------------------------------------------------ state

    def _compute_measurements(self) -> list[Measurement]:
        if self.calibration is None:
            return []
        return [self.calibration.measure(a, b) for a, b in self._measurement_pixels]

    def _clear_measurement_state(self) -> None:
        self._measurement_pixels.clear()
        self.pending_measurement_point = None
        self.measurements = []
        self._selected_row = -1

    def _set_spin_values(self, length1: float, length2: float) -> None:
        self.length1_spin.blockSignals(True)
        self.length2_spin.blockSignals(True)
        self.length1_spin.setValue(float(length1))
        self.length2_spin.setValue(float(length2))
        self.length1_spin.blockSignals(False)
        self.length2_spin.blockSignals(False)

    def _recalculate_calibration(self) -> None:
        if self.image_bgr is None or len(self.calibration_points) != 4:
            self.calibration = None
            self._last_calibration_error = None
            return
        height, width = self.image_bgr.shape[:2]
        p = self.calibration_points
        try:
            model = calibrate_cross(
                p[0],
                p[1],
                p[2],
                p[3],
                length1_cm=self.length1_spin.value(),
                length2_cm=self.length2_spin.value(),
                image_size=(width, height),
            )
        except CalibrationError as exc:
            self.calibration = None
            self._last_calibration_error = str(exc)
            self._clear_measurement_state()
        else:
            self.calibration = model
            self._last_calibration_error = None

    def _refresh_all(self) -> None:
        self.measurements = self._compute_measurements()
        if self._selected_row >= len(self.measurements):
            self._selected_row = len(self.measurements) - 1
        self._refresh_overlays()
        self._rebuild_measurement_list()
        self._refresh_controls()
        self._update_instructions()
        self._update_calibration_display()

    # --------------------------------------------------------------- overlays

    def _refresh_overlays(self) -> None:
        self.view.clear_overlays()
        if self.image_bgr is None:
            return
        points = self.calibration_points
        calibration = self.calibration
        calibration_mode = self.mode == "calibration"

        def length1() -> float:
            return calibration.length1_cm if calibration is not None else self.length1_spin.value()

        def length2() -> float:
            return calibration.length2_cm if calibration is not None else self.length2_spin.value()

        if len(points) >= 2:
            p1, p2 = points[0], points[1]
            self.view.add_overlay_line(p1, p2, CAL_LINE1_RGB, width=3.2)
            midpoint = ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)
            offset = perpendicular_offset(p1, p2, 24.0)
            self.view.add_overlay_label(
                f"REF1: {length1():.2f} cm", midpoint, CAL_LINE1_RGB, offset
            )
        if len(points) >= 4:
            p1, p2 = points[2], points[3]
            self.view.add_overlay_line(p1, p2, CAL_LINE2_RGB, width=3.2)
            midpoint = ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)
            offset = perpendicular_offset(p1, p2, 24.0)
            self.view.add_overlay_label(
                f"REF2: {length2():.2f} cm", midpoint, CAL_LINE2_RGB, offset
            )

        if calibration_mode:
            colors = (CAL_LINE1_RGB, CAL_LINE1_RGB, CAL_LINE2_RGB, CAL_LINE2_RGB)
            for index, point in enumerate(points):
                self.view.add_overlay_marker(
                    point, colors[index], text=str(index + 1), radius=10.0
                )

        if calibration is not None:
            self.view.add_overlay_marker(
                calibration.intersection,
                INTERSECTION_RGB,
                text="",
                radius=7.0,
                filled=False,
            )

        for index, measurement in enumerate(self.measurements, start=1):
            self.view.add_overlay_line(
                measurement.start, measurement.end, MEASUREMENT_RGB, width=3.2
            )
            self.view.add_overlay_marker(measurement.start, MEASUREMENT_RGB, radius=4.5)
            self.view.add_overlay_marker(measurement.end, MEASUREMENT_RGB, radius=4.5)
            midpoint = (
                (measurement.start[0] + measurement.end[0]) / 2.0,
                (measurement.start[1] + measurement.end[1]) / 2.0,
            )
            offset = perpendicular_offset(measurement.start, measurement.end, 24.0)
            self.view.add_overlay_label(
                f"M{index}: {measurement.distance_cm:.2f} cm / "
                f"{measurement.distance_mm:.1f} mm",
                midpoint,
                MEASUREMENT_RGB,
                offset,
            )

        if self.pending_measurement_point is not None:
            self.view.add_overlay_marker(
                self.pending_measurement_point,
                MEASUREMENT_PENDING_RGB,
                text="1",
                radius=11.0,
            )

    # ---------------------------------------------------------- list / status

    def _rebuild_measurement_list(self) -> None:
        self.measurement_list.blockSignals(True)
        self.measurement_list.clear()
        for index, measurement in enumerate(self.measurements, start=1):
            item = QListWidgetItem(
                f"M{index}:  {measurement.distance_cm:8.2f} cm  "
                f"({measurement.distance_mm:8.1f} mm)"
            )
            item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            self.measurement_list.addItem(item)
        if 0 <= self._selected_row < self.measurement_list.count():
            self.measurement_list.setCurrentRow(self._selected_row)
        else:
            self.measurement_list.setCurrentRow(-1)
        self.measurement_list.blockSignals(False)
        count = len(self.measurements)
        self.measurement_summary_label.setText(
            f"{count} measurement{'s' if count != 1 else ''}"
        )

    def _refresh_controls(self) -> None:
        has_image = self.image_bgr is not None
        calibrated = self.calibration is not None
        has_measurements = bool(self.measurements)
        has_measurement_state = bool(self._measurement_pixels) or (
            self.pending_measurement_point is not None
        )
        self.act_load_cal.setEnabled(has_image)
        self.act_save_cal.setEnabled(calibrated)
        self.act_export_image.setEnabled(calibrated)
        self.act_export_csv.setEnabled(calibrated and has_measurements)
        self.act_fit.setEnabled(has_image)
        self.detect_btn.setEnabled(has_image)
        self.manual_btn.setEnabled(has_image and not self.manual_calibration)
        self.manual_btn.setText(
            "Manual Mode Active" if self.manual_calibration else "Edit Points Manually"
        )
        manual_available = has_image and self.manual_calibration
        self.cal_undo_btn.setEnabled(manual_available and bool(self.calibration_points))
        self.cal_reset_btn.setEnabled(
            manual_available and (bool(self.calibration_points) or calibrated)
        )
        self.undo_measurement_btn.setEnabled(calibrated and has_measurement_state)
        self.delete_measurement_btn.setEnabled(
            calibrated and 0 <= self._selected_row < len(self.measurements)
        )
        self.clear_measurements_btn.setEnabled(calibrated and has_measurement_state)

    def _update_instructions(self) -> None:
        if self.image_bgr is None:
            self.cal_instruction_label.setText(
                "Load an image containing a bright-red laser cross. "
                "The cross is detected automatically."
            )
            self.meas_instruction_label.setText("Calibration required. Load an image first.")
            return

        count = len(self.calibration_points)
        if self.manual_calibration:
            if self._detection_error and count == 0 and self.calibration is None:
                cal_text = (
                    f"Automatic detection failed: {self._detection_error} "
                    "Click the four endpoints manually or press Detect Cross to retry."
                )
            elif count == 0:
                cal_text = "Manual mode: click the START of laser line 1 (red)."
            elif count == 1:
                cal_text = "Manual mode: click the END of laser line 1 (red)."
            elif count == 2:
                cal_text = "Manual mode: click the START of laser line 2 (green)."
            elif count == 3:
                cal_text = "Manual mode: click the END of laser line 2 (green)."
            elif self.calibration is not None:
                cal_text = (
                    "Manual calibration complete. Switch to the Measurement tab, "
                    "or use Undo Point / Reset Calibration to change the points."
                )
            else:
                cal_text = (
                    "Calibration invalid. Use Undo Point or Reset Calibration to correct "
                    "the selection, or press Detect Cross."
                )
        elif self.calibration is not None:
            if self._detection_warnings():
                cal_text = (
                    "Cross detected, but confidence is limited. Verify the overlay or "
                    "use Edit Points Manually; enter/confirm the REF1 and REF2 lengths."
                )
            elif self.detected_cross is not None:
                cal_text = (
                    "Cross detected automatically. Enter/confirm the actual REF1 and "
                    "REF2 lengths. Use Edit Points Manually only if the overlay is wrong."
                )
            else:
                cal_text = (
                    "Calibration loaded. Enter/confirm the REF1 and REF2 lengths, or "
                    "switch to the Measurement tab."
                )
        elif self._detection_error:
            cal_text = (
                f"Automatic detection failed: {self._detection_error} "
                "Use Edit Points Manually to select the four endpoints, or press "
                "Detect Cross to retry."
            )
        else:
            cal_text = (
                "Press Detect Cross to find the laser cross automatically, or use "
                "Edit Points Manually."
            )
        self.cal_instruction_label.setText(cal_text)

        if self.calibration is None:
            self.meas_instruction_label.setText(
                "Calibration required. Complete the Calibration tab before measuring."
            )
        elif self.pending_measurement_point is not None:
            self.meas_instruction_label.setText(
                "Measurement mode: click the SECOND point (Esc cancels the pending point)."
            )
        else:
            self.meas_instruction_label.setText(
                "Measurement mode: click two points on the image to measure the distance between them."
            )

    def _detection_warnings(self) -> tuple[str, ...]:
        if self.detected_cross is None:
            return ()
        return self.detected_cross.warnings

    def _update_calibration_display(self) -> None:
        if self.image_bgr is None:
            self.cal_status_label.setText("Status: No image loaded")
            self.cal_status_label.setStyleSheet("QLabel { font-weight: bold; color: #9aa4b2; }")
            self.cal_details.setPlainText(
                "Open an image containing a bright-red laser cross.\n\n"
                "Calibration procedure:\n"
                "1. The laser cross is detected automatically when the image loads.\n"
                "2. Enter the real end-to-end length of REF1 and REF2 in centimetres.\n"
                "3. Verify the red and green overlays. If they are wrong or detection "
                "fails, click Edit Points Manually and select the four endpoints.\n"
                "4. Press Detect Cross to retry automatic detection."
            )
            return

        calibration = self.calibration
        if calibration is not None:
            detection_warnings = self._detection_warnings()
            if detection_warnings:
                self.cal_status_label.setText(
                    "Status: Calibrated (verify automatic detection)"
                )
                self.cal_status_label.setStyleSheet(
                    "QLabel { font-weight: bold; color: #ffb74d; }"
                )
            elif self.detected_cross is not None:
                self.cal_status_label.setText(
                    "Status: Calibrated (automatic detection)"
                )
                self.cal_status_label.setStyleSheet(
                    "QLabel { font-weight: bold; color: #66bb6a; }"
                )
            elif self.manual_calibration:
                self.cal_status_label.setText("Status: Calibrated (manual points)")
                self.cal_status_label.setStyleSheet(
                    "QLabel { font-weight: bold; color: #66bb6a; }"
                )
            else:
                self.cal_status_label.setText("Status: Calibrated (loaded calibration)")
                self.cal_status_label.setStyleSheet(
                    "QLabel { font-weight: bold; color: #66bb6a; }"
                )

            px_per_cm1 = calibration.pixel_length1 / calibration.length1_cm
            px_per_cm2 = calibration.pixel_length2 / calibration.length2_cm
            if self.detected_cross is not None:
                detection_line = (
                    f"Detection: automatic (confidence "
                    f"{self.detected_cross.confidence:.2f})"
                )
            elif self.manual_calibration:
                detection_line = "Detection: manual point selection"
            else:
                detection_line = "Detection: loaded calibration"
            lines = [
                "Calibration: VALID",
                f"Image: {calibration.image_width} x {calibration.image_height} px",
                detection_line,
                "",
                f"REF1: {calibration.length1_cm:.3f} cm | "
                f"{calibration.pixel_length1:.2f} px | {px_per_cm1:.3f} px/cm",
                f"REF2: {calibration.length2_cm:.3f} cm | "
                f"{calibration.pixel_length2:.2f} px | {px_per_cm2:.3f} px/cm",
                "",
                f"Intersection: ({calibration.intersection[0]:.2f}, "
                f"{calibration.intersection[1]:.2f}) px",
                f"REF1 split at intersection: {calibration.split1 * 100.0:.1f}% / "
                f"{(1.0 - calibration.split1) * 100.0:.1f}%",
                f"REF2 split at intersection: {calibration.split2 * 100.0:.1f}% / "
                f"{(1.0 - calibration.split2) * 100.0:.1f}%",
                f"Image angle between references: {calibration.pixel_angle_deg:.2f} deg "
                "(mapped to 90 deg in world coordinates)",
                f"Affine condition number: {calibration.condition_number:.3f}",
                "",
                "Affine matrix (px -> cm):",
            ]
            for row in calibration.affine:
                lines.append("  [{: .6f}  {: .6f}  {: .6f}]".format(*row))
            all_warnings = list(calibration.warnings) + list(detection_warnings)
            if all_warnings:
                lines.append("")
                lines.extend(f"WARNING: {warning}" for warning in all_warnings)
            lines.extend(
                [
                    "",
                    "Model: planar affine (orthogonal reference axes).",
                    "Not corrected: perspective distortion; off-plane objects.",
                ]
            )
            self.cal_details.setPlainText("\n".join(lines))
            return

        count = len(self.calibration_points)
        if count == 4 and self._last_calibration_error:
            self.cal_status_label.setText("Status: Invalid reference selection")
            self.cal_status_label.setStyleSheet("QLabel { font-weight: bold; color: #ef5350; }")
            self.cal_details.setPlainText(
                "Calibration: INVALID\n\n"
                f"{self._last_calibration_error}\n\n"
                "Use Undo Point to correct the last point or Reset Calibration to start "
                "again, or press Detect Cross to retry automatic detection."
            )
            return

        if self._detection_error and count == 0:
            self.cal_status_label.setText("Status: Not calibrated - detection failed")
            self.cal_status_label.setStyleSheet("QLabel { font-weight: bold; color: #ffb74d; }")
            self.cal_details.setPlainText(
                "Calibration: NOT COMPLETE\n\n"
                f"Automatic detection failed: {self._detection_error}\n\n"
                "Options:\n"
                "- Press Detect Cross to retry automatic detection.\n"
                "- Click Edit Points Manually and select the four endpoints in order "
                "(REF1 start, REF1 end, REF2 start, REF2 end).\n\n"
                "Tip: bright, continuous red lines with clearly visible ends and moderate "
                "background clutter give the most reliable automatic detection."
            )
            return

        self.cal_status_label.setText(f"Status: Not calibrated ({count}/4 points selected)")
        self.cal_status_label.setStyleSheet("QLabel { font-weight: bold; color: #ffb74d; }")
        names = ["REF1 start", "REF1 end", "REF2 start", "REF2 end"]
        lines = ["Calibration: NOT COMPLETE", "", "Manual calibration mode.", ""]
        for index, name in enumerate(names):
            if index < count:
                x, y = self.calibration_points[index]
                lines.append(f"{name}: ({x:.2f}, {y:.2f}) px")
            else:
                lines.append(f"{name}: not selected")
        lines.extend(
            [
                "",
                "Select the four endpoints in order, then enter the actual length of each line.",
                "The intersection is calculated from the two lines and is not assumed to be a midpoint.",
            ]
        )
        self.cal_details.setPlainText("\n".join(lines))

    def _set_status(self, message: str, timeout_ms: int = 8000) -> None:
        self.statusBar().showMessage(message, timeout_ms)

    def _show_error(self, title: str, message: str) -> None:
        QMessageBox.critical(self, title, message)

    def _show_warning(self, title: str, message: str) -> None:
        QMessageBox.warning(self, title, message)

    # ------------------------------------------------------------- user input

    def _on_image_clicked(self, x: float, y: float) -> None:
        if self.image_bgr is None:
            return
        point = (float(x), float(y))
        if self.mode == "calibration":
            if not self.manual_calibration:
                self._set_status(
                    "The laser cross is detected automatically. Use Edit Points Manually "
                    "to change the points, or press Detect Cross to retry.",
                    12000,
                )
                return
            if len(self.calibration_points) >= 4:
                self._set_status(
                    "Four reference points are already selected. Use Undo Point or "
                    "Reset Calibration to change them."
                )
                return
            self.detected_cross = None
            self._detection_error = None
            self.calibration_points.append(point)
            if len(self.calibration_points) == 4:
                self._recalculate_calibration()
                self._refresh_all()
                if self.calibration is not None:
                    self._set_status(
                        "Calibration complete. Switch to the Measurement tab to measure distances."
                    )
                else:
                    self._set_status(
                        f"Calibration failed: {self._last_calibration_error}", 12000
                    )
            else:
                self._refresh_all()
                self._set_status(
                    f"Reference point {len(self.calibration_points)} of 4 selected."
                )
            return

        if self.calibration is None:
            self._set_status(
                "Calibration required. Complete the Calibration tab before measuring."
            )
            return
        if self.pending_measurement_point is None:
            self.pending_measurement_point = point
            self._refresh_all()
            self._set_status("First measurement point selected. Click the second point.")
            return

        start = self.pending_measurement_point
        self._measurement_pixels.append((start, point))
        self.pending_measurement_point = None
        self._selected_row = len(self._measurement_pixels) - 1
        self._refresh_all()
        measurement = self.measurements[self._selected_row]
        self._set_status(
            f"M{self._selected_row + 1}: {measurement.distance_cm:.2f} cm "
            f"({measurement.distance_mm:.1f} mm)"
        )

    def _on_mode_changed(self, index: int) -> None:
        if index != 1 and self.pending_measurement_point is not None:
            self.pending_measurement_point = None
        if index == 1 and self.calibration is None:
            self._set_status("Calibration required before measuring.")
        else:
            self._set_status(f"{self.mode.title()} mode.")
        self._refresh_all()

    def _on_reference_length_changed(self, value: float) -> None:
        if len(self.calibration_points) == 4:
            self._recalculate_calibration()
        self._refresh_all()

    def _on_cursor_moved(self, x: float, y: float) -> None:
        if self.image_bgr is None or x < 0.0 or y < 0.0:
            self.cursor_status_label.setText("x: --   y: -- px")
            return
        self.cursor_status_label.setText(f"x: {x:.2f}   y: {y:.2f} px")

    def _on_zoom_changed(self, scale: float) -> None:
        self.zoom_status_label.setText(f"Zoom: {scale * 100.0:.0f}%")

    def _on_measurement_selected(self) -> None:
        self._selected_row = self.measurement_list.currentRow()
        self._refresh_controls()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape and self.pending_measurement_point is not None:
            self.pending_measurement_point = None
            self._refresh_all()
            self._set_status("Pending measurement cancelled.")
            event.accept()
            return
        if (
            event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace)
            and self.mode == "measurement"
            and 0 <= self._selected_row < len(self.measurements)
        ):
            self.delete_selected_measurement()
            event.accept()
            return
        super().keyPressEvent(event)

    # -------------------------------------------------------------- commands

    def _on_detect_cross_clicked(self) -> None:
        self.detect_cross(notify_error=True)

    def enter_manual_calibration(self) -> None:
        if self.image_bgr is None:
            self._set_status("Open an image first.")
            return
        if self.manual_calibration:
            self._set_status("Manual point selection is already active.")
            return
        self.manual_calibration = True
        self._detection_error = None
        self._refresh_all()
        if self.calibration_points:
            self._set_status(
                "Manual point mode. Use Undo Point or Reset Calibration to replace "
                "the existing points."
            )
        else:
            self._set_status("Manual point mode. Select the four reference endpoints.")

    def detect_cross(self, notify_error: bool = False) -> bool:
        """Detect the laser cross and replace the calibration if successful."""
        if self.image_bgr is None:
            message = "Load an image before detecting the laser cross."
            if notify_error:
                self._show_warning("Detect Cross", message)
            self._set_status(message)
            return False

        try:
            detected = detect_laser_cross(self.image_bgr)
        except CrossDetectionError as exc:
            message = str(exc)
            if self.calibration is None:
                self.detected_cross = None
                self._detection_error = message
                self.manual_calibration = True
                self._refresh_all()
                self._set_status(f"Automatic detection failed: {message}", 12000)
            else:
                self._set_status(
                    f"Automatic detection failed; existing calibration kept: {message}",
                    12000,
                )
            if notify_error:
                self._show_warning("Detect Cross", message)
            return False

        points = [
            detected.line1.start,
            detected.line1.end,
            detected.line2.start,
            detected.line2.end,
        ]
        height, width = self.image_bgr.shape[:2]
        try:
            model = calibrate_cross(
                points[0],
                points[1],
                points[2],
                points[3],
                length1_cm=self.length1_spin.value(),
                length2_cm=self.length2_spin.value(),
                image_size=(width, height),
            )
        except CalibrationError as exc:
            message = (
                f"Detected lines could not produce a valid calibration: {exc} "
                "Use Edit Points Manually."
            )
            if self.calibration is None:
                self.detected_cross = None
                self._detection_error = message
                self.manual_calibration = True
                self._refresh_all()
                self._set_status(f"Automatic detection failed: {message}", 12000)
            else:
                self._set_status(
                    f"Automatic detection failed; existing calibration kept: {message}",
                    12000,
                )
            if notify_error:
                self._show_warning("Detect Cross", message)
            return False

        self._clear_measurement_state()
        self.calibration_points = points
        self.calibration = model
        self.detected_cross = detected
        self._detection_error = None
        self._last_calibration_error = None
        self.manual_calibration = False
        self._refresh_all()
        if detected.warnings:
            self._set_status(
                f"Cross detected (confidence {detected.confidence:.2f}); "
                "verify the overlay and enter/confirm REF1 and REF2 lengths.",
                12000,
            )
        else:
            self._set_status(
                "Cross detected automatically. Enter/confirm the REF1 and REF2 lengths.",
                12000,
            )
        return True

    def undo_calibration_point(self) -> None:
        if not self.calibration_points:
            self._set_status("No calibration points to undo.")
            return
        self.manual_calibration = True
        self.detected_cross = None
        self._detection_error = None
        self.calibration_points.pop()
        self.calibration = None
        self._last_calibration_error = None
        self._clear_measurement_state()
        self._refresh_all()
        self._set_status(
            f"Removed last reference point ({len(self.calibration_points)}/4 remain)."
        )

    def reset_calibration(self) -> None:
        if not self.calibration_points and self.calibration is None:
            self._set_status("Calibration is already reset.")
            return
        self.manual_calibration = True
        self.detected_cross = None
        self._detection_error = None
        self.calibration_points.clear()
        self.calibration = None
        self._last_calibration_error = None
        self._clear_measurement_state()
        self._refresh_all()
        self._set_status("Calibration reset. Measurements cleared.")

    def undo_measurement(self) -> None:
        if self.calibration is None:
            self._set_status("Calibration required before measuring.")
            return
        if self.pending_measurement_point is not None:
            self.pending_measurement_point = None
            self._refresh_all()
            self._set_status("Pending measurement cancelled.")
            return
        if not self._measurement_pixels:
            self._set_status("No measurements to undo.")
            return
        self._measurement_pixels.pop()
        self._selected_row = len(self._measurement_pixels) - 1
        self._refresh_all()
        self._set_status("Removed last measurement.")

    def delete_selected_measurement(self) -> None:
        row = self.measurement_list.currentRow()
        if row < 0 or row >= len(self._measurement_pixels):
            self._set_status("Select a measurement to delete.")
            return
        self._measurement_pixels.pop(row)
        if self._measurement_pixels:
            self._selected_row = min(row, len(self._measurement_pixels) - 1)
        else:
            self._selected_row = -1
        self._refresh_all()
        self._set_status(f"Deleted measurement M{row + 1}.")

    def clear_measurements(self) -> None:
        if not self._measurement_pixels and self.pending_measurement_point is None:
            self._set_status("No measurements to clear.")
            return
        self._clear_measurement_state()
        self._refresh_all()
        self._set_status("All measurements cleared.")

    # ------------------------------------------------------- file operations

    @staticmethod
    def _ensure_extension(
        path: str, allowed: set[str], default_suffix: str
    ) -> str:
        file_path = Path(path)
        if file_path.suffix.lower() in allowed:
            return str(file_path)
        return str(file_path.with_name(file_path.name + default_suffix))

    def _default_path(self, suffix: str) -> str:
        stem = Path(self.image_path).stem if self.image_path else "lasercal"
        return str(Path(self._last_dir) / f"{stem}{suffix}")

    def load_image_file(self, path: str) -> bool:
        try:
            image = load_image(path)
        except ImageIOError as exc:
            self._show_error("Open Image", str(exc))
            self._set_status(f"Could not open image: {exc}")
            return False

        self.image_bgr = image
        self.image_path = str(path)
        self._last_dir = str(Path(path).parent)
        self.calibration_points.clear()
        self.calibration = None
        self.manual_calibration = False
        self.detected_cross = None
        self._detection_error = None
        self._last_calibration_error = None
        self._clear_measurement_state()
        self._set_spin_values(DEFAULT_LINE_LENGTH_CM, DEFAULT_LINE_LENGTH_CM)

        rgb = np.ascontiguousarray(image[:, :, ::-1])
        height, width = rgb.shape[:2]
        qimage = QImage(
            rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888
        ).copy()
        self.view.set_image(qimage)
        self.tabs.setCurrentIndex(0)
        self.image_info_label.setText(f"{Path(path).name}\n{width} x {height} px")
        self.view.fit_to_window()
        detected = self.detect_cross(notify_error=False)
        if detected:
            self._set_status(
                f"Loaded {Path(path).name} ({width} x {height} px). "
                "Cross detected automatically. Enter/confirm the REF1 and REF2 lengths.",
                12000,
            )
        elif self._detection_error:
            self._set_status(
                f"Loaded {Path(path).name} ({width} x {height} px). "
                f"Automatic detection failed: {self._detection_error} "
                "Use Edit Points Manually or press Detect Cross.",
                15000,
            )
        else:
            self._set_status(
                f"Loaded {Path(path).name} ({width} x {height} px)."
            )
        return True

    def save_calibration_file(self, path: str) -> bool:
        if self.calibration is None:
            self._show_warning("Save Calibration", "There is no valid calibration to save.")
            return False
        target = self._ensure_extension(path, {".json"}, ".json")
        try:
            save_calibration(target, self.calibration, self.image_path)
        except CalibrationDataError as exc:
            self._show_error("Save Calibration", str(exc))
            return False
        self._last_dir = str(Path(target).parent)
        self._set_status(f"Calibration saved to {Path(target).name}.")
        return True

    def load_calibration_file(self, path: str) -> bool:
        if self.image_bgr is None:
            self._show_warning("Load Calibration", "Load an image before loading a calibration.")
            return False
        height, width = self.image_bgr.shape[:2]
        try:
            model = load_calibration(path, image_size=(width, height))
        except CalibrationDataError as exc:
            self._show_error("Load Calibration", str(exc))
            self._set_status(f"Could not load calibration: {exc}")
            return False

        self._clear_measurement_state()
        self.calibration_points = [
            model.line1_start,
            model.line1_end,
            model.line2_start,
            model.line2_end,
        ]
        self.calibration = model
        self.manual_calibration = False
        self.detected_cross = None
        self._detection_error = None
        self._last_calibration_error = None
        self._set_spin_values(model.length1_cm, model.length2_cm)
        self._last_dir = str(Path(path).parent)
        self._refresh_all()
        self._set_status(f"Calibration loaded from {Path(path).name}.")
        return True

    def export_annotated_image_file(self, path: str) -> bool:
        if self.image_bgr is None:
            self._show_warning("Export Annotated Image", "Load an image first.")
            return False
        if self.calibration is None:
            self._show_warning(
                "Export Annotated Image", "Complete a valid calibration before exporting."
            )
            return False
        target = self._ensure_extension(
            path, {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}, ".png"
        )
        try:
            annotated = render_annotated_image(
                self.image_bgr, self.calibration, self.measurements
            )
            save_image(target, annotated)
        except (ValueError, ImageIOError) as exc:
            self._show_error("Export Annotated Image", str(exc))
            return False
        self._last_dir = str(Path(target).parent)
        self._set_status(f"Annotated image exported to {Path(target).name}.")
        return True

    def export_csv_file(self, path: str) -> bool:
        if self.calibration is None:
            self._show_warning("Export CSV", "Complete a valid calibration before exporting.")
            return False
        if not self.measurements:
            self._show_warning("Export CSV", "There are no measurements to export.")
            return False
        target = self._ensure_extension(path, {".csv"}, ".csv")
        try:
            write_measurements_csv(target, self.measurements)
        except CalibrationDataError as exc:
            self._show_error("Export CSV", str(exc))
            return False
        self._last_dir = str(Path(target).parent)
        self._set_status(f"Measurements exported to {Path(target).name}.")
        return True

    # --------------------------------------------------------- dialog wrappers

    def _open_image_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", self._last_dir, IMAGE_FILTER
        )
        if not path:
            return
        if self.calibration_points or self._measurement_pixels:
            reply = QMessageBox.question(
                self,
                "Open Image",
                "Loading a new image clears the current calibration and all measurements. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        self.load_image_file(path)

    def _save_calibration_dialog(self) -> None:
        if self.calibration is None:
            self._show_warning("Save Calibration", "There is no valid calibration to save.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Calibration", self._default_path("_calibration.json"), JSON_FILTER
        )
        if path:
            self.save_calibration_file(path)

    def _load_calibration_dialog(self) -> None:
        if self.image_bgr is None:
            self._show_warning("Load Calibration", "Load an image before loading a calibration.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Calibration", self._last_dir, JSON_FILTER
        )
        if path:
            self.load_calibration_file(path)

    def _export_image_dialog(self) -> None:
        if self.calibration is None:
            self._show_warning(
                "Export Annotated Image", "Complete a valid calibration before exporting."
            )
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Annotated Image",
            self._default_path("_annotated.png"),
            EXPORT_IMAGE_FILTER,
        )
        if path:
            self.export_annotated_image_file(path)

    def _export_csv_dialog(self) -> None:
        if not self.measurements:
            self._show_warning("Export CSV", "There are no measurements to export.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", self._default_path("_measurements.csv"), CSV_FILTER
        )
        if path:
            self.export_csv_file(path)


def main(argv: list[str] | None = None) -> int:
    import sys

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv if argv is None else argv)
        app.setApplicationName("LaserCal")
    window = MainWindow()
    window.show()
    return app.exec()
