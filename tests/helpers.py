"""Synthetic planar-scene generators for LaserCal tests."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

LENGTH1_CM = 65.0
LENGTH2_CM = 55.0
LINE1_WORLD = (np.array([-15.0, 0.0]), np.array([50.0, 0.0]))
LINE2_WORLD = (np.array([12.0, -22.0]), np.array([12.0, 33.0]))
INTERSECTION_WORLD = np.array([12.0, 0.0])

TEST_SEGMENTS = [
    (np.array([18.0, 5.0]), np.array([38.0, 5.0]), 20.0),
    (np.array([18.0, 5.0]), np.array([38.0, 25.0]), math.hypot(20.0, 20.0)),
    (np.array([18.0, 25.0]), np.array([38.0, 5.0]), math.hypot(20.0, 20.0)),
    (np.array([38.0, 5.0]), np.array([38.0, 25.0]), 20.0),
    (np.array([0.0, 0.0]), np.array([3.0, 4.0]), 5.0),
    (np.array([12.0, 0.0]), np.array([20.0, 15.0]), math.hypot(8.0, 15.0)),
]


def transform_matrix(
    angle_deg: float,
    sx: float,
    sy: float,
    shear: float,
) -> np.ndarray:
    """Return a 2x2 world-cm -> pixel linear map: R(angle) @ [[sx, shear], [0, sy]]."""
    angle = math.radians(angle_deg)
    rotation = np.array(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
        dtype=float,
    )
    scale_shear = np.array([[sx, shear], [0.0, sy]], dtype=float)
    return rotation @ scale_shear


def build_geometry(
    angle_deg: float = 23.0,
    sx: float = 7.5,
    sy: float = 4.2,
    shear: float = 1.3,
    margin: float = 220.0,
) -> dict[str, Any]:
    """Build an anisotropic/sheared/rotated synthetic scene and positive pixel coords."""
    linear = transform_matrix(angle_deg, sx, sy, shear)
    all_world = [
        LINE1_WORLD[0],
        LINE1_WORLD[1],
        LINE2_WORLD[0],
        LINE2_WORLD[1],
        INTERSECTION_WORLD,
    ]
    for start, end, _ in TEST_SEGMENTS:
        all_world.extend([start, end])
    raw = np.array([linear @ point for point in all_world])
    min_xy = raw.min(axis=0)
    offset = np.array([margin, margin]) - min_xy
    width = int(math.ceil(float(raw[:, 0].max() - min_xy[0] + 2.0 * margin)))
    height = int(math.ceil(float(raw[:, 1].max() - min_xy[1] + 2.0 * margin)))

    def to_pixel(point) -> np.ndarray:
        return linear @ np.asarray(point, dtype=float) + offset

    line1_px = (to_pixel(LINE1_WORLD[0]), to_pixel(LINE1_WORLD[1]))
    line2_px = (to_pixel(LINE2_WORLD[0]), to_pixel(LINE2_WORLD[1]))
    return {
        "linear": linear,
        "offset": offset,
        "width": width,
        "height": height,
        "to_pixel": to_pixel,
        "line1_px": line1_px,
        "line2_px": line2_px,
        "intersection_px": to_pixel(INTERSECTION_WORLD),
        "angle_deg": angle_deg,
        "sx": sx,
        "sy": sy,
        "shear": shear,
        "margin": margin,
    }


def render_geometry(geometry: dict[str, Any], background: int = 28) -> np.ndarray:
    """Render the reference cross and known test object onto a synthetic BGR image."""
    width = geometry["width"]
    height = geometry["height"]
    image = np.full((height, width, 3), background, dtype=np.uint8)

    to_pixel = geometry["to_pixel"]

    def pt(point) -> tuple[int, int]:
        px = to_pixel(point)
        return (int(round(px[0])), int(round(px[1])))

    laser_bgr = (90, 90, 255)
    cv2.line(image, pt(LINE1_WORLD[0]), pt(LINE1_WORLD[1]), laser_bgr, 3, cv2.LINE_AA)
    cv2.line(image, pt(LINE2_WORLD[0]), pt(LINE2_WORLD[1]), laser_bgr, 3, cv2.LINE_AA)

    corners = [
        pt(np.array([18.0, 5.0])),
        pt(np.array([38.0, 5.0])),
        pt(np.array([38.0, 25.0])),
        pt(np.array([18.0, 25.0])),
    ]
    cv2.polylines(image, [np.array(corners, dtype=np.int32)], True, (60, 200, 220), 2, cv2.LINE_AA)
    cv2.circle(image, pt(np.array([0.0, 0.0])), 4, (220, 180, 60), -1, cv2.LINE_AA)
    cv2.circle(image, pt(np.array([3.0, 4.0])), 4, (220, 180, 60), -1, cv2.LINE_AA)
    return image


def create_synthetic_scene(
    tmp_path: Path,
    *,
    angle_deg: float = 23.0,
    sx: float = 7.5,
    sy: float = 4.2,
    shear: float = 1.3,
    filename: str = "synthetic_scene.png",
) -> dict[str, Any]:
    geometry = build_geometry(angle_deg, sx, sy, shear)
    image = render_geometry(geometry)
    image_path = tmp_path / filename
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    encoded.tofile(str(image_path))
    geometry["image"] = image
    geometry["image_path"] = image_path
    return geometry
