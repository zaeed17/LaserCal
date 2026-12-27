"""Automatic detection of a bright-red laser reference cross.

The detector uses only OpenCV and NumPy so it can be reused without Qt.  It
looks for two strong, non-parallel red line segments with visible endpoints and
an intersection strictly between both sets of endpoints.  The geometry math is
still performed by :mod:`lasercal.core`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Sequence

import cv2
import numpy as np

Point = tuple[float, float]

MAX_WORK_DIMENSION = 1400
MIN_CROSS_ANGLE_DEG = 12.0
MIN_LINE_LENGTH_FRACTION = 0.055
HARD_MIN_CONFIDENCE = 0.50
LOW_CONFIDENCE_THRESHOLD = 0.66
INTERSECTION_MARGIN = 0.03

_ANGLE_MERGE_RAD = np.radians(4.5)
_OFFSET_MERGE_FRACTION = 0.012
_MAX_CLUSTER_CANDIDATES = 12


class CrossDetectionError(ValueError):
    """Raised when a reliable laser cross cannot be detected."""


@dataclass(frozen=True)
class DetectedLine:
    """One detected reference line in original-image pixel coordinates."""

    start: Point
    end: Point
    support_px: int
    coverage: float
    residual_px: float
    pixel_length: float
    score: float


@dataclass(frozen=True)
class DetectedCross:
    """The two automatically detected reference lines."""

    line1: DetectedLine
    line2: DetectedLine
    intersection: Point
    confidence: float
    warnings: tuple[str, ...] = ()
    method: str = "bright-red-line-detection"


@dataclass(frozen=True)
class _MaskSettings:
    name: str
    hue_tolerance: int
    sat_min: int
    val_min: int
    red_min: int
    red_excess_min: int


_STRICT_MASK = _MaskSettings("strict", 10, 85, 125, 125, 28)
_RELAXED_MASK = _MaskSettings("relaxed", 16, 55, 70, 80, 14)


@dataclass(frozen=True)
class _Candidate:
    start: np.ndarray
    end: np.ndarray
    theta: float
    support_px: int
    coverage: float
    residual_px: float
    pixel_length: float
    score: float

    @property
    def midpoint(self) -> np.ndarray:
        return (self.start + self.end) * 0.5


@dataclass(frozen=True)
class _Pair:
    first: _Candidate
    second: _Candidate
    intersection: np.ndarray
    angle_deg: float
    confidence: float


# --------------------------------------------------------------------- mask


def _red_mask(image_bgr: np.ndarray, settings: _MaskSettings) -> np.ndarray:
    """Return a boolean mask of bright red pixels (including saturated cores)."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].astype(np.int16)
    sat = hsv[:, :, 1].astype(np.int16)
    val = hsv[:, :, 2].astype(np.int16)
    hsv_red = (
        ((hue <= settings.hue_tolerance) | (hue >= 180 - settings.hue_tolerance))
        & (sat >= settings.sat_min)
        & (val >= settings.val_min)
    )

    b = image_bgr[:, :, 0].astype(np.int16)
    g = image_bgr[:, :, 1].astype(np.int16)
    r = image_bgr[:, :, 2].astype(np.int16)
    excess = r - np.maximum(g, b)
    dominant_red = (r >= settings.red_min) & (excess >= settings.red_excess_min)
    return hsv_red | dominant_red


def _prepare_image(image_bgr: Any) -> np.ndarray:
    if not isinstance(image_bgr, np.ndarray):
        raise CrossDetectionError("Image must be a NumPy BGR array.")
    image = image_bgr
    if image.size == 0 or image.ndim not in (2, 3):
        raise CrossDetectionError("Image is empty or has an unsupported shape.")
    if image.dtype != np.uint8:
        raise CrossDetectionError("Image must have dtype uint8.")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.shape[2] != 3:
        raise CrossDetectionError("Image must have 1, 3 or 4 channels.")
    if image.shape[0] < 24 or image.shape[1] < 24:
        raise CrossDetectionError("Image is too small to detect a laser cross.")
    return np.ascontiguousarray(image)


# --------------------------------------------------------------- geometry


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.hypot(vector[0], vector[1]))
    if norm <= 1e-12:
        return np.array([1.0, 0.0], dtype=float)
    return vector / norm


def _canonical_theta(direction: np.ndarray) -> float:
    return float(np.arctan2(direction[1], direction[0])) % float(np.pi)


def _angle_distance_rad(a: float, b: float) -> float:
    diff = abs(a - b) % float(np.pi)
    return float(min(diff, float(np.pi) - diff))


def _direction(theta: float) -> np.ndarray:
    return np.array([np.cos(theta), np.sin(theta)], dtype=float)


def _normal(direction: np.ndarray) -> np.ndarray:
    return np.array([-direction[1], direction[0]], dtype=float)


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _perpendicular_distance(point: np.ndarray, theta: float, anchor: np.ndarray) -> float:
    return abs(float(np.dot(_normal(_direction(theta)), point - anchor)))


def _inside_fraction(value: float, margin: float = INTERSECTION_MARGIN) -> bool:
    return margin < value < 1.0 - margin


# -------------------------------------------------------------- line fit


def _fit_and_measure_line(
    points: np.ndarray,
    theta: float,
    anchor: np.ndarray,
    diagonal: float,
    corridor: float,
) -> _Candidate | None:
    """Fit a line through red pixels near a seed line and locate its ends."""
    if len(points) < 12:
        return None
    anchor = np.asarray(anchor, dtype=float)
    direction = _direction(theta)
    half = float(corridor)
    selected = np.zeros(0, dtype=bool)
    inliers = points

    for _ in range(3):
        normal = _normal(direction)
        rel = points - anchor
        perp = rel @ normal
        selected = np.abs(perp) <= half
        if int(selected.sum()) < 12:
            return None
        inliers = points[selected]
        mean = inliers.mean(axis=0)
        centered = inliers - mean
        covariance = centered.T @ centered
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        except np.linalg.LinAlgError:
            return None
        major = int(np.argmax(eigenvalues))
        new_direction = eigenvectors[:, major]
        if float(np.dot(new_direction, direction)) < 0.0:
            new_direction = -new_direction
        direction = _unit(new_direction)
        anchor = mean
        normal = _normal(direction)
        perp_new = (inliers - mean) @ normal
        mad = float(np.median(np.abs(perp_new - np.median(perp_new))))
        sigma = 1.4826 * mad
        half = max(2.5, min(corridor, max(3.2 * sigma, 2.5)))

    normal = _normal(direction)
    perp = (points - anchor) @ normal
    selected = np.abs(perp) <= half
    if int(selected.sum()) < 12:
        return None
    support_points = points[selected]

    t_values = (support_points - anchor) @ direction
    if t_values.size < 12 or float(t_values.max() - t_values.min()) < 4.0:
        return None

    bin_width = 2.0
    t_min = float(t_values.min())
    bin_indices = np.floor((t_values - t_min) / bin_width).astype(np.int64)
    bin_count = int(bin_indices.max()) + 1
    counts = np.bincount(bin_indices, minlength=bin_count)
    occupied = np.flatnonzero(counts > 0)
    if occupied.size == 0:
        return None

    gap_px = max(5.0, 0.018 * diagonal)
    gap_bins = max(1, int(round(gap_px / bin_width)))
    split_at = np.flatnonzero(np.diff(occupied) > gap_bins + 1) + 1
    runs = np.split(occupied, split_at)

    best_metrics: tuple[float, int, int, int, float, float, float] | None = None
    for run in runs:
        if run.size == 0:
            continue
        span_first = int(run[0])
        span_last = int(run[-1])
        span_counts = counts[span_first : span_last + 1]
        positive = span_counts[span_counts > 0]
        if positive.size == 0:
            continue
        median_count = float(np.median(positive))
        edge_threshold = max(1.0, 0.22 * median_count)
        valid_local = np.flatnonzero(span_counts >= edge_threshold)
        if valid_local.size == 0:
            continue
        first = span_first + int(valid_local[0])
        last = span_first + int(valid_local[-1])
        if last <= first:
            continue
        region_counts = counts[first : last + 1]
        valid_bins = region_counts >= edge_threshold
        support_pixels = int(region_counts.sum())
        if support_pixels < 20:
            continue
        coverage = float(valid_bins.mean())
        in_range = (bin_indices >= first) & (bin_indices <= last)
        if not np.any(in_range):
            continue
        region_t = t_values[in_range]
        t0 = float(region_t.min())
        t1 = float(region_t.max())
        length = t1 - t0
        if length < 4.0:
            continue
        in_region = (t_values >= t0) & (t_values <= t1)
        region_perp = perp[selected][in_region]
        residual = float(np.sqrt(np.mean(region_perp**2))) if region_perp.size else 0.0
        run_weight = support_pixels * (0.55 + 0.45 * coverage)
        if best_metrics is None or run_weight > best_metrics[0]:
            best_metrics = (run_weight, support_pixels, first, last, coverage, t0, t1)

    if best_metrics is None:
        return None

    _, support_pixels, first, last, coverage, t0, t1 = best_metrics
    in_range = (bin_indices >= first) & (bin_indices <= last)
    region_perp = perp[selected][in_range] if np.any(in_range) else np.zeros(0)
    residual = float(np.sqrt(np.mean(region_perp**2))) if region_perp.size else 0.0
    length = t1 - t0

    norm_span = min(1.0, length / max(1.0, 0.28 * diagonal))
    residual_abs_score = float(
        np.clip(1.0 - residual / max(1.0, 0.03 * diagonal), 0.25, 1.0)
    )
    residual_len_score = float(
        np.clip(1.0 - residual / max(1.0, 0.04 * length), 0.25, 1.0)
    )
    residual_score = 0.5 * residual_abs_score + 0.5 * residual_len_score
    score = float(np.clip(coverage * (0.40 + 0.60 * norm_span) * residual_score, 0.0, 1.0))

    start = anchor + t0 * direction
    end = anchor + t1 * direction
    return _Candidate(
        start=start,
        end=end,
        theta=_canonical_theta(direction),
        support_px=support_pixels,
        coverage=coverage,
        residual_px=residual,
        pixel_length=float(length),
        score=score,
    )


def _cluster_segments(
    segments: np.ndarray,
    diagonal: float,
) -> list[dict[str, Any]]:
    """Group collinear Hough segments into candidate line clusters."""
    angle_tol = _ANGLE_MERGE_RAD
    offset_tol = max(6.0, _OFFSET_MERGE_FRACTION * diagonal)
    raw: list[tuple[float, float, np.ndarray]] = []
    for x1, y1, x2, y2 in segments.reshape(-1, 4):
        p1 = np.array([float(x1), float(y1)], dtype=float)
        p2 = np.array([float(x2), float(y2)], dtype=float)
        delta = p2 - p1
        length = float(np.hypot(delta[0], delta[1]))
        if length < 2.0:
            continue
        theta = _canonical_theta(delta)
        raw.append((length, theta, (p1 + p2) * 0.5))
    raw.sort(key=lambda item: item[0], reverse=True)

    clusters: list[dict[str, Any]] = []
    for length, theta, midpoint in raw:
        target = None
        for cluster in clusters:
            if _angle_distance_rad(theta, cluster["theta"]) > angle_tol:
                continue
            offset = _perpendicular_distance(midpoint, cluster["theta"], cluster["anchor"])
            if offset <= offset_tol:
                target = cluster
                break
        if target is None:
            clusters.append(
                {
                    "weight": length,
                    "mid_sum": midpoint * length,
                    "cos2": length * float(np.cos(2.0 * theta)),
                    "sin2": length * float(np.sin(2.0 * theta)),
                    "theta": theta,
                    "anchor": midpoint.copy(),
                    "segments": 1,
                }
            )
        else:
            target["weight"] += length
            target["mid_sum"] = target["mid_sum"] + midpoint * length
            target["cos2"] += length * float(np.cos(2.0 * theta))
            target["sin2"] += length * float(np.sin(2.0 * theta))
            target["theta"] = (
                0.5 * float(np.arctan2(target["sin2"], target["cos2"]))
            ) % float(np.pi)
            target["anchor"] = target["mid_sum"] / target["weight"]
            target["segments"] += 1
    return clusters


def _same_physical_line(a: _Candidate, b: _Candidate, diagonal: float) -> bool:
    if _angle_distance_rad(a.theta, b.theta) > np.radians(5.5):
        return False
    offset = _perpendicular_distance(b.midpoint, a.theta, a.midpoint)
    return offset <= max(6.0, 0.016 * diagonal)


def _candidate_lines(
    mask: np.ndarray,
    width: int,
    height: int,
) -> list[_Candidate]:
    diagonal = float(np.hypot(width, height))
    binary = (mask.astype(np.uint8)) * 255
    if int(np.count_nonzero(binary)) < 40:
        return []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    min_line_length = max(12, int(round(MIN_LINE_LENGTH_FRACTION * diagonal)))
    max_line_gap = max(4, int(round(0.025 * diagonal)))
    min_votes = max(14, int(round(0.022 * diagonal)))
    segments = cv2.HoughLinesP(
        binary,
        1,
        np.pi / 360.0,
        min_votes,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )
    if segments is None:
        return []
    clusters = _cluster_segments(segments, diagonal)
    clusters.sort(key=lambda c: c["weight"], reverse=True)

    ys, xs = np.nonzero(mask)
    if xs.size < 40:
        return []
    points = np.column_stack((xs.astype(float), ys.astype(float)))
    corridor = max(3.0, 0.009 * diagonal)

    measured: list[_Candidate] = []
    for cluster in clusters[:_MAX_CLUSTER_CANDIDATES]:
        candidate = _fit_and_measure_line(
            points,
            float(cluster["theta"]),
            np.asarray(cluster["anchor"], dtype=float),
            diagonal,
            corridor,
        )
        if candidate is None:
            continue
        if candidate.pixel_length < min_line_length:
            continue
        measured.append(candidate)

    measured.sort(key=lambda c: c.score, reverse=True)
    unique: list[_Candidate] = []
    for candidate in measured:
        if any(_same_physical_line(candidate, existing, diagonal) for existing in unique):
            continue
        unique.append(candidate)
        if len(unique) >= 8:
            break
    return unique


def _intersection_and_angle(
    first: _Candidate,
    second: _Candidate,
) -> tuple[np.ndarray, float, float, float] | None:
    r = first.end - first.start
    s = second.end - second.start
    len_r = float(np.hypot(r[0], r[1]))
    len_s = float(np.hypot(s[0], s[1]))
    if len_r < 1e-9 or len_s < 1e-9:
        return None
    denom = _cross2(r, s)
    if abs(denom) <= 1e-9 * len_r * len_s:
        return None
    q_minus_p = second.start - first.start
    t = _cross2(q_minus_p, s) / denom
    u = _cross2(q_minus_p, r) / denom
    if not (_inside_fraction(t) and _inside_fraction(u)):
        return None
    cosine = abs(float(np.dot(r, s)) / (len_r * len_s))
    angle_deg = float(np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0))))
    if angle_deg < MIN_CROSS_ANGLE_DEG:
        return None
    intersection = first.start + t * r
    return intersection, t, u, angle_deg


def _best_pair(candidates: Sequence[_Candidate]) -> _Pair | None:
    if len(candidates) < 2:
        return None
    best: _Pair | None = None
    for index, first in enumerate(candidates):
        for second in candidates[index + 1 :]:
            geometry = _intersection_and_angle(first, second)
            if geometry is None:
                continue
            intersection, _, _, angle_deg = geometry
            angle_factor = float(np.sin(np.radians(angle_deg))) ** 0.30
            confidence = float(
                np.clip(
                    np.sqrt(max(0.0, first.score) * max(0.0, second.score)) * angle_factor,
                    0.0,
                    1.0,
                )
            )
            if best is None or confidence > best.confidence:
                best = _Pair(
                    first=first,
                    second=second,
                    intersection=intersection,
                    angle_deg=angle_deg,
                    confidence=confidence,
                )
    return best


# --------------------------------------------------------------- public API


def _label_and_orient(pair: _Pair) -> tuple[_Candidate, _Candidate]:
    def shallow_angle(candidate: _Candidate) -> float:
        delta = candidate.end - candidate.start
        return float(np.arctan2(abs(float(delta[1])), abs(float(delta[0]))))

    first, second = pair.first, pair.second
    angle_first = shallow_angle(first)
    angle_second = shallow_angle(second)
    if abs(angle_first - angle_second) < np.radians(1.5):
        if (second.pixel_length, second.score) > (first.pixel_length, first.score):
            first, second = second, first
    elif angle_second < angle_first:
        first, second = second, first

    # REF1 reads left-to-right; REF2 reads top-to-bottom.
    if first.end[0] < first.start[0] - 1e-9 or (
        abs(first.end[0] - first.start[0]) <= 1e-9 and first.end[1] < first.start[1]
    ):
        first = replace(first, start=first.end.copy(), end=first.start.copy())
    if second.end[1] < second.start[1] - 1e-9 or (
        abs(second.end[1] - second.start[1]) <= 1e-9 and second.end[0] < second.start[0]
    ):
        second = replace(second, start=second.end.copy(), end=second.start.copy())
    return first, second


def _to_detected_line(candidate: _Candidate, fallback_scale: float = 1.0) -> DetectedLine:
    return DetectedLine(
        start=(float(candidate.start[0]), float(candidate.start[1])),
        end=(float(candidate.end[0]), float(candidate.end[1])),
        support_px=int(round(candidate.support_px * fallback_scale * fallback_scale)),
        coverage=float(candidate.coverage),
        residual_px=float(candidate.residual_px * fallback_scale),
        pixel_length=float(candidate.pixel_length * fallback_scale),
        score=float(candidate.score),
    )


def _map_candidate(
    candidate: _Candidate,
    sx: float,
    sy: float,
) -> _Candidate:
    direction = _unit((candidate.end - candidate.start) * np.array([sx, sy]))
    scale_avg = 0.5 * (sx + sy)
    mapped = replace(
        candidate,
        start=candidate.start * np.array([sx, sy]),
        end=candidate.end * np.array([sx, sy]),
        theta=_canonical_theta(direction),
        support_px=int(round(candidate.support_px * sx * sy)),
        residual_px=candidate.residual_px * scale_avg,
        pixel_length=candidate.pixel_length * scale_avg,
    )
    return mapped


def _refine_on_full_resolution(
    image: np.ndarray,
    settings: _MaskSettings,
    pair: _Pair,
    work_size: tuple[int, int],
) -> tuple[_Candidate, _Candidate, _Pair] | None:
    height, width = image.shape[:2]
    work_width, work_height = work_size
    sx = width / float(work_width)
    sy = height / float(work_height)
    mapped_first = _map_candidate(pair.first, sx, sy)
    mapped_second = _map_candidate(pair.second, sx, sy)

    full_mask = _red_mask(image, settings)
    ys, xs = np.nonzero(full_mask)
    if xs.size < 80 or xs.size > 2_000_000:
        return None
    points = np.column_stack((xs.astype(float), ys.astype(float)))
    diagonal = float(np.hypot(width, height))
    corridor = max(4.0, 0.009 * diagonal)

    refined_first = _fit_and_measure_line(
        points,
        mapped_first.theta,
        mapped_first.midpoint,
        diagonal,
        corridor,
    )
    refined_second = _fit_and_measure_line(
        points,
        mapped_second.theta,
        mapped_second.midpoint,
        diagonal,
        corridor,
    )
    if refined_first is None or refined_second is None:
        return None
    if refined_first.pixel_length < max(12.0, MIN_LINE_LENGTH_FRACTION * diagonal):
        return None
    if refined_second.pixel_length < max(12.0, MIN_LINE_LENGTH_FRACTION * diagonal):
        return None
    geometry = _intersection_and_angle(refined_first, refined_second)
    if geometry is None:
        return None
    intersection, _, _, angle_deg = geometry
    angle_factor = float(np.sin(np.radians(angle_deg))) ** 0.30
    confidence = float(
        np.clip(
            np.sqrt(refined_first.score * refined_second.score) * angle_factor,
            0.0,
            1.0,
        )
    )
    refined_pair = _Pair(
        first=refined_first,
        second=refined_second,
        intersection=intersection,
        angle_deg=angle_deg,
        confidence=confidence,
    )
    return refined_first, refined_second, refined_pair


def detect_laser_cross(image_bgr: np.ndarray) -> DetectedCross:
    """Detect a bright-red laser cross with visible segment endpoints.

    Returns endpoints in original image pixel coordinates.  Raises
    :class:`CrossDetectionError` if two distinct, sufficiently supported
    intersecting lines cannot be found.
    """
    image = _prepare_image(image_bgr)
    height, width = image.shape[:2]
    max_dim = max(width, height)
    scale = min(1.0, MAX_WORK_DIMENSION / float(max_dim))
    if scale < 1.0:
        work_width = max(24, int(round(width * scale)))
        work_height = max(24, int(round(height * scale)))
        work_image = cv2.resize(
            image, (work_width, work_height), interpolation=cv2.INTER_AREA
        )
    else:
        work_width, work_height = width, height
        work_image = image

    best_failure: _Pair | None = None
    for settings in (_STRICT_MASK, _RELAXED_MASK):
        work_mask = _red_mask(work_image, settings)
        candidates = _candidate_lines(work_mask, work_width, work_height)
        pair = _best_pair(candidates)
        if pair is None:
            continue
        if best_failure is None or pair.confidence > best_failure.confidence:
            best_failure = pair
        if pair.confidence < HARD_MIN_CONFIDENCE:
            continue

        refined = _refine_on_full_resolution(
            image, settings, pair, (work_width, work_height)
        )
        if refined is not None:
            full_first, full_second, usable_pair = refined
            if usable_pair.confidence >= HARD_MIN_CONFIDENCE:
                first, second = _label_and_orient(usable_pair)
                confidence = usable_pair.confidence
                warnings = _build_warnings(first, second, confidence)
                return DetectedCross(
                    line1=_to_detected_line(first),
                    line2=_to_detected_line(second),
                    intersection=(
                        float(usable_pair.intersection[0]),
                        float(usable_pair.intersection[1]),
                    ),
                    confidence=float(confidence),
                    warnings=warnings,
                )

        mapped_first = _map_candidate(pair.first, width / work_width, height / work_height)
        mapped_second = _map_candidate(pair.second, width / work_width, height / work_height)
        geometry = _intersection_and_angle(mapped_first, mapped_second)
        if geometry is None:
            continue
        intersection, _, _, angle_deg = geometry
        angle_factor = float(np.sin(np.radians(angle_deg))) ** 0.30
        confidence = float(
            np.clip(
                np.sqrt(mapped_first.score * mapped_second.score) * angle_factor,
                0.0,
                1.0,
            )
        )
        if confidence < HARD_MIN_CONFIDENCE:
            continue
        usable_pair = _Pair(
            first=mapped_first,
            second=mapped_second,
            intersection=intersection,
            angle_deg=angle_deg,
            confidence=confidence,
        )
        first, second = _label_and_orient(usable_pair)
        warnings = _build_warnings(first, second, confidence)
        return DetectedCross(
            line1=_to_detected_line(first),
            line2=_to_detected_line(second),
            intersection=(float(intersection[0]), float(intersection[1])),
            confidence=confidence,
            warnings=warnings,
        )

    if best_failure is not None:
        raise CrossDetectionError(
            "A bright-red cross was only weakly detected "
            f"(confidence {best_failure.confidence:.2f}). Reposition the cross or "
            "use Edit Points Manually to select its endpoints."
        )
    raise CrossDetectionError(
        "Could not detect two bright-red laser lines with visible ends and an "
        "intersection between both lines. Check the image or use Edit Points "
        "Manually."
    )


def _build_warnings(
    first: _Candidate,
    second: _Candidate,
    confidence: float,
) -> tuple[str, ...]:
    warnings: list[str] = []
    if confidence < LOW_CONFIDENCE_THRESHOLD:
        warnings.append(
            f"Low automatic detection confidence ({confidence:.2f}). "
            "Verify the red and green overlays or use Edit Points Manually."
        )
    for index, line in ((1, first), (2, second)):
        if line.coverage < 0.58:
            warnings.append(
                f"REF{index} appears fragmented (coverage {line.coverage * 100.0:.0f}%). "
                "Verify its endpoints."
            )
    return tuple(warnings)
