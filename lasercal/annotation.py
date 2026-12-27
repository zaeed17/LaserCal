"""OpenCV rendering of calibration and measurement overlays for export."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .core import CalibrationModel, Measurement
from .theme import (
    CAL_LINE1_RGB,
    CAL_LINE2_RGB,
    INTERSECTION_RGB,
    LABEL_BG_RGB,
    MEASUREMENT_RGB,
    TEXT_RGB,
    rgb_to_bgr,
)

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _draw_outlined_line(
    image: np.ndarray,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color_bgr: tuple[int, int, int],
    thickness: int,
) -> None:
    a = (int(round(p1[0])), int(round(p1[1])))
    b = (int(round(p2[0])), int(round(p2[1])))
    cv2.line(image, a, b, (15, 15, 15), thickness + 3, cv2.LINE_AA)
    cv2.line(image, a, b, color_bgr, thickness, cv2.LINE_AA)


def _draw_endpoint(
    image: np.ndarray,
    point: tuple[float, float],
    color_bgr: tuple[int, int, int],
    radius: int,
) -> None:
    center = (int(round(point[0])), int(round(point[1])))
    cv2.circle(image, center, radius + 2, (15, 15, 15), -1, cv2.LINE_AA)
    cv2.circle(image, center, radius, color_bgr, -1, cv2.LINE_AA)
    cv2.circle(image, center, max(1, radius // 3), (250, 250, 250), -1, cv2.LINE_AA)


def _draw_label(
    image: np.ndarray,
    text: str,
    anchor: tuple[float, float],
    color_bgr: tuple[int, int, int],
    font_scale: float,
    font_thickness: int,
) -> None:
    height, width = image.shape[:2]
    (text_w, text_h), baseline = cv2.getTextSize(text, FONT, font_scale, font_thickness)
    pad_x = max(6, int(round(font_scale * 10)))
    pad_y = max(4, int(round(font_scale * 7)))
    box_w = text_w + 2 * pad_x
    box_h = text_h + baseline + 2 * pad_y
    x0 = int(round(anchor[0] - box_w / 2.0))
    y0 = int(round(anchor[1] - box_h / 2.0))
    x0 = max(0, min(x0, max(0, width - box_w)))
    y0 = max(0, min(y0, max(0, height - box_h)))
    x1 = min(width, x0 + box_w)
    y1 = min(height, y0 + box_h)
    if x1 <= x0 or y1 <= y0:
        return

    background_bgr = rgb_to_bgr(LABEL_BG_RGB)
    overlay = image.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), background_bgr, -1)
    cv2.addWeighted(overlay, 0.82, image, 0.18, 0.0, image)
    cv2.rectangle(image, (x0, y0), (x1, y1), color_bgr, max(1, font_thickness), cv2.LINE_AA)
    text_origin = (x0 + pad_x, min(y1 - pad_y - 1, y0 + pad_y + text_h))
    cv2.putText(
        image,
        text,
        text_origin,
        FONT,
        font_scale,
        rgb_to_bgr(TEXT_RGB),
        font_thickness,
        cv2.LINE_AA,
    )


def _label_anchor(
    p1: tuple[float, float],
    p2: tuple[float, float],
    offset: float,
    image_shape: tuple[int, ...],
) -> tuple[float, float]:
    height, width = image_shape[:2]
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = float(np.hypot(dx, dy))
    if length <= 1e-9:
        return ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)
    mx = (p1[0] + p2[0]) / 2.0
    my = (p1[1] + p2[1]) / 2.0
    nx, ny = -dy / length, dx / length
    candidates = [
        (mx + nx * offset, my + ny * offset),
        (mx - nx * offset, my - ny * offset),
    ]
    margin = 16.0
    for cx, cy in candidates:
        if margin <= cx <= width - margin and margin <= cy <= height - margin:
            return (cx, cy)
    return candidates[0]


def render_annotated_image(
    image_bgr: np.ndarray,
    calibration: CalibrationModel | None = None,
    measurements: Sequence[Measurement] = (),
) -> np.ndarray:
    """Return a copy of the original-resolution image with all overlays drawn."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Cannot annotate an empty image.")
    annotated = image_bgr.copy()
    height, width = annotated.shape[:2]
    base = min(height, width)
    thickness = max(2, int(round(base / 420.0)))
    circle_radius = max(4, int(round(base / 130.0)))
    font_scale = max(0.42, min(1.0, base / 1350.0))
    font_thickness = max(1, int(round(base / 800.0)))
    label_offset = max(24.0, base * 0.045)

    line1_color = rgb_to_bgr(CAL_LINE1_RGB)
    line2_color = rgb_to_bgr(CAL_LINE2_RGB)
    measurement_color = rgb_to_bgr(MEASUREMENT_RGB)

    if calibration is not None:
        _draw_outlined_line(
            annotated, calibration.line1_start, calibration.line1_end, line1_color, thickness
        )
        _draw_outlined_line(
            annotated, calibration.line2_start, calibration.line2_end, line2_color, thickness
        )
        _draw_endpoint(annotated, calibration.line1_start, line1_color, circle_radius)
        _draw_endpoint(annotated, calibration.line1_end, line1_color, circle_radius)
        _draw_endpoint(annotated, calibration.line2_start, line2_color, circle_radius)
        _draw_endpoint(annotated, calibration.line2_end, line2_color, circle_radius)

        intersection = (int(round(calibration.intersection[0])), int(round(calibration.intersection[1])))
        intersection_color = rgb_to_bgr(INTERSECTION_RGB)
        cv2.circle(
            annotated,
            intersection,
            max(4, int(round(circle_radius * 0.75))),
            (15, 15, 15),
            thickness + 2,
            cv2.LINE_AA,
        )
        cv2.circle(
            annotated,
            intersection,
            max(4, int(round(circle_radius * 0.75))),
            intersection_color,
            thickness,
            cv2.LINE_AA,
        )

        ref1_anchor = _label_anchor(
            calibration.line1_start,
            calibration.line1_end,
            label_offset,
            annotated.shape,
        )
        _draw_label(
            annotated,
            f"REF1  {calibration.length1_cm:.2f} cm",
            ref1_anchor,
            line1_color,
            font_scale,
            font_thickness,
        )
        ref2_anchor = _label_anchor(
            calibration.line2_start,
            calibration.line2_end,
            label_offset,
            annotated.shape,
        )
        _draw_label(
            annotated,
            f"REF2  {calibration.length2_cm:.2f} cm",
            ref2_anchor,
            line2_color,
            font_scale,
            font_thickness,
        )

    for index, measurement in enumerate(measurements, start=1):
        _draw_outlined_line(
            annotated,
            measurement.start,
            measurement.end,
            measurement_color,
            thickness,
        )
        endpoint_radius = max(3, circle_radius - 2)
        _draw_endpoint(annotated, measurement.start, measurement_color, endpoint_radius)
        _draw_endpoint(annotated, measurement.end, measurement_color, endpoint_radius)
        anchor = _label_anchor(
            measurement.start,
            measurement.end,
            label_offset * 0.85,
            annotated.shape,
        )
        _draw_label(
            annotated,
            f"M{index}  {measurement.distance_cm:.2f} cm / {measurement.distance_mm:.1f} mm",
            anchor,
            measurement_color,
            font_scale,
            font_thickness,
        )

    return annotated
