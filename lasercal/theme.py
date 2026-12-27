"""Shared colour palette for Qt display and OpenCV export."""

from __future__ import annotations

CAL_LINE1_RGB = (255, 82, 82)      # red
CAL_LINE2_RGB = (76, 175, 80)      # green
MEASUREMENT_RGB = (0, 188, 212)    # cyan
MEASUREMENT_PENDING_RGB = (255, 193, 7)  # amber
INTERSECTION_RGB = (255, 235, 59)  # yellow
TEXT_RGB = (255, 255, 255)
LABEL_BG_RGB = (20, 24, 30)


def rgb_to_bgr(color: tuple[int, int, int]) -> tuple[int, int, int]:
    r, g, b = color
    return (b, g, r)
