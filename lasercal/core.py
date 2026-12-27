"""LaserCal calculation core.

Pure NumPy/dataclass logic for calibrating a planar image from two
perpendicular laser reference lines and measuring distances.  This module has
no Qt or OpenCV dependency so it can be reused by CSI GMeasure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

DEFAULT_LINE_LENGTH_CM = 65.0

# Relative determinant below which the two reference directions are treated as
# parallel/numerically degenerate.
PARALLEL_SINE_TOL = 1e-4

# A condition number above this means the reference geometry is too degenerate
# to produce a trustworthy inverse mapping.
MAX_CONDITION_NUMBER = 1e15

# Warning threshold: small endpoint errors can be noticeably amplified.
CONDITION_WARNING = 25.0

INTERSECTION_TOL = 1e-7

Point = tuple[float, float]


class CalibrationError(ValueError):
    """Raised when reference points or lengths cannot produce a valid calibration."""


@dataclass(frozen=True)
class Measurement:
    """A real-world distance measured between two original-image points."""

    start: Point
    end: Point
    distance_cm: float
    distance_mm: float


@dataclass(frozen=True)
class CalibrationModel:
    """Immutable affine calibration mapping original pixels to centimetres.

    Local world coordinates are anchored at ``line1_start``:
    line 1 runs along +X from 0 to ``length1_cm`` and line 2 runs along +Y,
    perpendicular to line 1, with length ``length2_cm``.
    """

    line1_start: Point
    line1_end: Point
    line2_start: Point
    line2_end: Point
    length1_cm: float
    length2_cm: float
    intersection: Point
    split1: float
    split2: float
    pixel_length1: float
    pixel_length2: float
    pixel_angle_deg: float
    affine: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    condition_number: float
    warnings: tuple[str, ...] = ()
    image_width: int | None = None
    image_height: int | None = None

    @property
    def affine_matrix(self) -> np.ndarray:
        """3x3 homogeneous affine matrix mapping pixel (x, y, 1) to cm."""
        return np.asarray(self.affine, dtype=float)

    @property
    def linear_matrix(self) -> np.ndarray:
        """2x2 linear part (orientation, scale, shear) of the mapping."""
        return self.affine_matrix[:2, :2]

    @property
    def world_origin(self) -> Point:
        """World coordinates of the calibration anchor (line 1 start)."""
        return (0.0, 0.0)

    def pixel_to_world(self, point: Sequence[float]) -> Point:
        """Map one original-image point to local world coordinates in cm."""
        p = _coerce_point(point, "Point", image_size=None)
        out = self.affine_matrix @ np.array([p[0], p[1], 1.0], dtype=float)
        return (float(out[0]), float(out[1]))

    def world_to_pixel(self, point: Sequence[float]) -> Point:
        """Map local world coordinates in cm back to original-image pixels."""
        w = _coerce_point(point, "World point", image_size=None)
        inv = np.linalg.inv(self.affine_matrix)
        out = inv @ np.array([w[0], w[1], 1.0], dtype=float)
        return (float(out[0]), float(out[1]))

    def measure(self, start: Sequence[float], end: Sequence[float]) -> Measurement:
        """Measure the real-world distance between two original-image points."""
        p1 = _coerce_point(start, "Measurement start", image_size=None)
        p2 = _coerce_point(end, "Measurement end", image_size=None)
        delta = np.array([p2[0] - p1[0], p2[1] - p1[1]], dtype=float)
        world_delta = self.linear_matrix @ delta
        distance_cm = float(np.hypot(world_delta[0], world_delta[1]))
        return Measurement(
            start=p1,
            end=p2,
            distance_cm=distance_cm,
            distance_mm=distance_cm * 10.0,
        )

    @property
    def calibration_id(self) -> str:
        """Short human-readable identifier derived from the calibration data."""
        parts = (
            self.line1_start,
            self.line1_end,
            self.line2_start,
            self.line2_end,
            self.length1_cm,
            self.length2_cm,
        )
        return "|".join(f"{v:.6f}" for point in parts[:4] for v in point) + (
            f"|{self.length1_cm:.6f}|{self.length2_cm:.6f}"
        )


def _coerce_point(
    point: Sequence[float],
    label: str,
    image_size: tuple[int, int] | None,
) -> Point:
    try:
        arr = np.asarray(point, dtype=float)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(f"{label} must be a numeric (x, y) point.") from exc
    if arr.shape != (2,):
        raise CalibrationError(f"{label} must contain exactly two coordinates (x, y).")
    if not np.all(np.isfinite(arr)):
        raise CalibrationError(f"{label} coordinates must be finite numbers.")
    x, y = float(arr[0]), float(arr[1])
    if image_size is not None:
        width, height = image_size
        if not (0.0 <= x < width and 0.0 <= y < height):
            raise CalibrationError(
                f"{label} ({x:.2f}, {y:.2f}) lies outside the image "
                f"({width} x {height} px)."
            )
    return (x, y)


def _validate_length(length_cm: Any, label: str) -> float:
    try:
        value = float(length_cm)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(f"{label} length must be a number.") from exc
    if not math.isfinite(value):
        raise CalibrationError(f"{label} length must be a finite number.")
    if value <= 0.0:
        raise CalibrationError(f"{label} length must be greater than 0 cm.")
    return value


def _validate_image_size(image_size: Sequence[int] | None) -> tuple[int, int] | None:
    if image_size is None:
        return None
    try:
        width, height = int(image_size[0]), int(image_size[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise CalibrationError("Image size must be a (width, height) pair.") from exc
    if width <= 0 or height <= 0:
        raise CalibrationError("Image width and height must be positive.")
    return (width, height)


def _cross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def calibrate_cross(
    line1_start: Sequence[float],
    line1_end: Sequence[float],
    line2_start: Sequence[float],
    line2_end: Sequence[float],
    length1_cm: float = DEFAULT_LINE_LENGTH_CM,
    length2_cm: float = DEFAULT_LINE_LENGTH_CM,
    image_size: Sequence[int] | None = None,
) -> CalibrationModel:
    """Calibrate an image using two intersecting, physically perpendicular lines.

    Each line is defined by two manually selected end points in original image
    pixel coordinates.  ``length1_cm`` and ``length2_cm`` are the actual
    end-to-end lengths of those lines.  The intersection does not need to be
    the midpoint of either line (nor of both).

    The returned affine transform maps pixels to a local centimetre coordinate
    system in which the two reference lines are orthogonal.  It corrects
    anisotropic scale, shear/skew and in-plane rotation for a planar scene.
    It does not model perspective (projective) distortion.
    """
    size = _validate_image_size(image_size)
    p1a = _coerce_point(line1_start, "Line 1 start", size)
    p1b = _coerce_point(line1_end, "Line 1 end", size)
    p2a = _coerce_point(line2_start, "Line 2 start", size)
    p2b = _coerce_point(line2_end, "Line 2 end", size)
    l1 = _validate_length(length1_cm, "Line 1")
    l2 = _validate_length(length2_cm, "Line 2")

    a1 = np.array(p1a, dtype=float)
    a2 = np.array(p1b, dtype=float)
    b1 = np.array(p2a, dtype=float)
    b2 = np.array(p2b, dtype=float)

    u1 = a2 - a1
    u2 = b2 - b1
    n1 = float(np.linalg.norm(u1))
    n2 = float(np.linalg.norm(u2))
    if n1 <= 1e-9:
        raise CalibrationError("Line 1 start and end points must be different.")
    if n2 <= 1e-9:
        raise CalibrationError("Line 2 start and end points must be different.")

    den = _cross(u1, u2)
    sine = abs(den) / (n1 * n2)
    if sine < PARALLEL_SINE_TOL:
        raise CalibrationError(
            "The two reference lines are parallel or nearly parallel. "
            "Select two clearly crossing lines."
        )

    d = b1 - a1
    t1 = _cross(d, u2) / den
    t2 = _cross(d, u1) / den
    if not (INTERSECTION_TOL < t1 < 1.0 - INTERSECTION_TOL) or not (
        INTERSECTION_TOL < t2 < 1.0 - INTERSECTION_TOL
    ):
        raise CalibrationError(
            "The reference lines do not cross between their selected end points "
            f"(line 1 intersection at {t1 * 100.0:.1f}%, line 2 at {t2 * 100.0:.1f}%). "
            "Each line's end points must lie on opposite sides of the cross."
        )

    intersection = a1 + t1 * u1
    cosine = float(np.dot(u1, u2) / (n1 * n2))
    pixel_angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))

    # Columns of U are the pixel-space direction vectors of the two reference
    # lines.  T maps u1 to (L1, 0) and u2 to (0, L2), i.e. a physically
    # perpendicular pair of known lengths.  This uniquely fixes the 2x2
    # linear part of the affine mapping without averaging px/cm ratios.
    u_mat = np.column_stack((u1, u2))
    target = np.diag((l1, l2))
    try:
        linear = target @ np.linalg.inv(u_mat)
    except np.linalg.LinAlgError as exc:  # pragma: no cover - guarded above
        raise CalibrationError("The reference lines are degenerate.") from exc
    if not np.all(np.isfinite(linear)):
        raise CalibrationError("Calibration matrix is not finite.")

    condition = float(np.linalg.cond(linear))
    if not math.isfinite(condition) or condition > MAX_CONDITION_NUMBER:
        raise CalibrationError(
            "The selected reference geometry is too degenerate for a reliable "
            f"calibration (condition number {condition:.3g})."
        )

    translation = -(linear @ a1)
    affine = np.array(
        [
            [linear[0, 0], linear[0, 1], translation[0]],
            [linear[1, 0], linear[1, 1], translation[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )

    warnings: list[str] = []
    if condition > CONDITION_WARNING:
        warnings.append(
            f"High affine condition number ({condition:.2f}): "
            "small selection errors may be amplified."
        )
    if size is not None:
        width, height = size
        if not (0.0 <= intersection[0] < width and 0.0 <= intersection[1] < height):
            raise CalibrationError(
                f"The reference lines intersect outside the image "
                f"({intersection[0]:.1f}, {intersection[1]:.1f})."
            )

    return CalibrationModel(
        line1_start=p1a,
        line1_end=p1b,
        line2_start=p2a,
        line2_end=p2b,
        length1_cm=l1,
        length2_cm=l2,
        intersection=(float(intersection[0]), float(intersection[1])),
        split1=float(t1),
        split2=float(t2),
        pixel_length1=n1,
        pixel_length2=n2,
        pixel_angle_deg=pixel_angle_deg,
        affine=tuple(tuple(float(v) for v in row) for row in affine),
        condition_number=condition,
        warnings=tuple(warnings),
        image_width=size[0] if size else None,
        image_height=size[1] if size else None,
    )


def pixel_to_world(calibration: CalibrationModel, points: Sequence[Sequence[float]]) -> np.ndarray:
    """Map an (N, 2) array (or single point) of pixels to world cm coordinates."""
    pts = np.asarray(points, dtype=float)
    single = pts.ndim == 1
    if single:
        pts = pts.reshape(1, -1)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise CalibrationError("Points must have shape (N, 2) or (2,).")
    if not np.all(np.isfinite(pts)):
        raise CalibrationError("Points must be finite.")
    homogeneous = np.column_stack((pts, np.ones(len(pts), dtype=float)))
    world = (calibration.affine_matrix @ homogeneous.T).T[:, :2]
    return world[0] if single else world


def measure_distance(
    calibration: CalibrationModel,
    start: Sequence[float],
    end: Sequence[float],
) -> Measurement:
    """Convenience wrapper around ``CalibrationModel.measure``."""
    return calibration.measure(start, end)


def reference_summary(calibration: CalibrationModel) -> dict[str, Any]:
    """Return serialisable calibration diagnostics for UI/reporting."""
    return {
        "intersection_px": list(calibration.intersection),
        "line1_split": calibration.split1,
        "line2_split": calibration.split2,
        "line1_pixel_length": calibration.pixel_length1,
        "line2_pixel_length": calibration.pixel_length2,
        "line1_px_per_cm": calibration.pixel_length1 / calibration.length1_cm,
        "line2_px_per_cm": calibration.pixel_length2 / calibration.length2_cm,
        "pixel_angle_deg": calibration.pixel_angle_deg,
        "condition_number": calibration.condition_number,
        "warnings": list(calibration.warnings),
    }
