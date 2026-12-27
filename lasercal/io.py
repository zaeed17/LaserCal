"""Image, calibration JSON and measurement CSV persistence for LaserCal."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .core import (
    CalibrationError,
    CalibrationModel,
    Measurement,
    calibrate_cross,
    reference_summary,
)

SCHEMA_VERSION = 1
APPLICATION_NAME = "LaserCal"
CSV_HEADER = [
    "measurement_id",
    "start_x_px",
    "start_y_px",
    "end_x_px",
    "end_y_px",
    "distance_cm",
    "distance_mm",
]


class ImageIOError(RuntimeError):
    """Raised when an image cannot be read or written."""


class CalibrationDataError(ValueError):
    """Raised when a calibration file is malformed or inconsistent."""


def load_image(path: str | os.PathLike[str]) -> np.ndarray:
    """Load an image as an 8-bit BGR array, including non-ASCII Windows paths."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ImageIOError(f"Image file not found: {file_path}")
    try:
        data = np.fromfile(str(file_path), dtype=np.uint8)
    except OSError as exc:
        raise ImageIOError(f"Could not read image file: {file_path}") from exc
    if data.size == 0:
        raise ImageIOError(f"Image file is empty: {file_path}")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ImageIOError(f"Unsupported or corrupted image file: {file_path}")
    if image.dtype != np.uint8:
        image = cv2.convertScaleAbs(image)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(image)


def save_image(path: str | os.PathLike[str], image_bgr: np.ndarray) -> None:
    """Write a BGR image using cv2.imencode so Unicode paths work."""
    file_path = Path(path)
    if image_bgr is None or image_bgr.size == 0:
        raise ImageIOError("Cannot save an empty image.")
    suffix = file_path.suffix.lower() or ".png"
    if suffix not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        suffix = ".png"
        file_path = file_path.with_suffix(".png")
    params: list[int] = []
    if suffix in {".jpg", ".jpeg"}:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
    ok, encoded = cv2.imencode(suffix, image_bgr, params)
    if not ok:
        raise ImageIOError(f"Could not encode image as {suffix}.")
    try:
        encoded.tofile(str(file_path))
    except OSError as exc:
        raise ImageIOError(f"Could not write image file: {file_path}") from exc


def calibration_to_dict(
    calibration: CalibrationModel,
    image_filename: str | None = None,
) -> dict[str, Any]:
    """Convert a calibration model into a JSON-serialisable document."""
    image_info: dict[str, Any] = {}
    if calibration.image_width is not None and calibration.image_height is not None:
        image_info["width"] = calibration.image_width
        image_info["height"] = calibration.image_height
    if image_filename:
        image_info["filename"] = Path(image_filename).name
    return {
        "application": APPLICATION_NAME,
        "schema_version": SCHEMA_VERSION,
        "image": image_info,
        "reference_lines": {
            "line1": {
                "start_px": list(calibration.line1_start),
                "end_px": list(calibration.line1_end),
                "length_cm": calibration.length1_cm,
            },
            "line2": {
                "start_px": list(calibration.line2_start),
                "end_px": list(calibration.line2_end),
                "length_cm": calibration.length2_cm,
            },
        },
        "affine_px_to_cm": [list(row) for row in calibration.affine],
        "diagnostics": reference_summary(calibration),
    }


def save_calibration(
    path: str | os.PathLike[str],
    calibration: CalibrationModel,
    image_filename: str | None = None,
) -> None:
    """Save calibration data as a versioned JSON document."""
    file_path = Path(path)
    payload = calibration_to_dict(calibration, image_filename=image_filename)
    try:
        file_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise CalibrationDataError(f"Could not write calibration file: {file_path}") from exc


def _get_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CalibrationDataError(f"{label} must be a JSON object.")
    return value


def _get_point(value: Any, label: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise CalibrationDataError(f"{label} must contain [x, y].")
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError) as exc:
        raise CalibrationDataError(f"{label} coordinates must be numbers.") from exc
    return (x, y)


def calibration_from_dict(
    payload: Any,
    image_size: tuple[int, int] | None = None,
) -> CalibrationModel:
    """Validate and rebuild a calibration model from a JSON document."""
    data = _get_mapping(payload, "Calibration document")
    if data.get("application") != APPLICATION_NAME:
        raise CalibrationDataError("This is not a LaserCal calibration file.")
    version = data.get("schema_version")
    if version != SCHEMA_VERSION:
        raise CalibrationDataError(
            f"Unsupported calibration schema version {version!r} "
            f"(expected {SCHEMA_VERSION})."
        )

    image_info = data.get("image")
    if not isinstance(image_info, dict):
        raise CalibrationDataError("Calibration file is missing image dimensions.")
    try:
        saved_size = (int(image_info["width"]), int(image_info["height"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise CalibrationDataError("Calibration image width/height are invalid.") from exc
    if saved_size[0] <= 0 or saved_size[1] <= 0:
        raise CalibrationDataError("Calibration image width/height must be positive.")
    if image_size is not None and tuple(int(v) for v in image_size) != saved_size:
        raise CalibrationDataError(
            "Calibration dimensions "
            f"{saved_size[0]} x {saved_size[1]} px do not match the current image "
            f"({int(image_size[0])} x {int(image_size[1])} px)."
        )

    lines = _get_mapping(data.get("reference_lines"), "reference_lines")
    line1 = _get_mapping(lines.get("line1"), "reference_lines.line1")
    line2 = _get_mapping(lines.get("line2"), "reference_lines.line2")
    start1 = _get_point(line1.get("start_px"), "line1.start_px")
    end1 = _get_point(line1.get("end_px"), "line1.end_px")
    start2 = _get_point(line2.get("start_px"), "line2.start_px")
    end2 = _get_point(line2.get("end_px"), "line2.end_px")
    try:
        length1 = float(line1["length_cm"])
        length2 = float(line2["length_cm"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CalibrationDataError("Reference line lengths are invalid.") from exc

    try:
        model = calibrate_cross(
            start1,
            end1,
            start2,
            end2,
            length1_cm=length1,
            length2_cm=length2,
            image_size=saved_size,
        )
    except CalibrationError as exc:
        raise CalibrationDataError(f"Invalid calibration data: {exc}") from exc

    stored_affine = data.get("affine_px_to_cm")
    if stored_affine is not None:
        try:
            stored = np.asarray(stored_affine, dtype=float)
        except (TypeError, ValueError) as exc:
            raise CalibrationDataError("Stored affine matrix is not numeric.") from exc
        if stored.shape != (3, 3) or not np.all(np.isfinite(stored)):
            raise CalibrationDataError("Stored affine matrix must be a finite 3 x 3 matrix.")
        if not np.allclose(stored, model.affine_matrix, rtol=1e-6, atol=1e-6):
            raise CalibrationDataError(
                "Stored affine matrix is inconsistent with the reference points and lengths."
            )
    return model


def load_calibration(
    path: str | os.PathLike[str],
    image_size: tuple[int, int] | None = None,
) -> CalibrationModel:
    """Load and validate calibration JSON, optionally checking image dimensions."""
    file_path = Path(path)
    if not file_path.is_file():
        raise CalibrationDataError(f"Calibration file not found: {file_path}")
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CalibrationDataError(f"Could not read calibration file: {file_path}") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CalibrationDataError(f"Calibration file is not valid JSON: {exc}") from exc
    return calibration_from_dict(payload, image_size=image_size)


def write_measurements_csv(
    path: str | os.PathLike[str],
    measurements: Sequence[Measurement],
) -> None:
    """Write all measurements to CSV with id and original-pixel coordinates."""
    file_path = Path(path)
    try:
        with file_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(CSV_HEADER)
            for index, measurement in enumerate(measurements, start=1):
                writer.writerow(
                    [
                        index,
                        f"{measurement.start[0]:.3f}",
                        f"{measurement.start[1]:.3f}",
                        f"{measurement.end[0]:.3f}",
                        f"{measurement.end[1]:.3f}",
                        f"{measurement.distance_cm:.4f}",
                        f"{measurement.distance_mm:.4f}",
                    ]
                )
    except OSError as exc:
        raise CalibrationDataError(f"Could not write CSV file: {file_path}") from exc
