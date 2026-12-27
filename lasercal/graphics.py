"""Reusable Qt graphics items and the original-coordinate image view."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsLineItem,
    QGraphicsScene,
    QGraphicsView,
    QWidget,
)


def qt_color(rgb: tuple[int, int, int], alpha: int = 255) -> QColor:
    return QColor(rgb[0], rgb[1], rgb[2], alpha)


def perpendicular_offset(
    p1: tuple[float, float],
    p2: tuple[float, float],
    distance: float,
) -> QPointF:
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = float(np.hypot(dx, dy))
    if length <= 1e-9:
        return QPointF(0.0, -distance)
    return QPointF(-dy / length * distance, dx / length * distance)


class LabelItem(QGraphicsItem):
    """A crisp, screen-constant label with a tinted background box."""

    def __init__(self, text: str, color: QColor, offset: QPointF | None = None) -> None:
        super().__init__()
        self._text = text
        self._color = QColor(color)
        self._font = QFont("Segoe UI", 9)
        self._font.setBold(True)
        metrics = QFontMetricsF(self._font)
        bounds = metrics.boundingRect(text)
        self._padding = 5.0
        width = bounds.width() + 2.0 * self._padding
        height = bounds.height() + 2.0 * self._padding
        off = offset if offset is not None else QPointF(0.0, 0.0)
        self._rect = QRectF(
            -width / 2.0 + off.x(), -height / 2.0 + off.y(), width, height
        )
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setZValue(8)

    def boundingRect(self) -> QRectF:  # noqa: N802
        return self._rect.adjusted(-2.0, -2.0, 2.0, 2.0)

    def paint(self, painter: QPainter, option, widget=None) -> None:  # noqa: N802
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(QBrush(QColor(18, 22, 28, 225)))
        painter.setPen(QPen(self._color, 1.4))
        painter.drawRoundedRect(self._rect, 4.0, 4.0)
        painter.setPen(QPen(QColor(255, 255, 255)))
        painter.setFont(self._font)
        painter.drawText(self._rect, Qt.AlignmentFlag.AlignCenter, self._text)


class MarkerItem(QGraphicsItem):
    """A screen-constant circular marker optionally containing a short label."""

    def __init__(
        self,
        text: str,
        color: QColor,
        radius: float = 9.0,
        filled: bool = True,
    ) -> None:
        super().__init__()
        self._text = text
        self._color = QColor(color)
        self._radius = radius
        self._filled = filled
        self._rect = QRectF(-radius, -radius, 2.0 * radius, 2.0 * radius)
        self._font = QFont("Segoe UI", 8)
        self._font.setBold(True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setZValue(9)

    def boundingRect(self) -> QRectF:  # noqa: N802
        return self._rect.adjusted(-3.0, -3.0, 3.0, 3.0)

    def paint(self, painter: QPainter, option, widget=None) -> None:  # noqa: N802
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self._filled:
            painter.setPen(QPen(QColor(15, 18, 22), 2.2))
            painter.setBrush(QBrush(self._color))
            painter.drawEllipse(self._rect)
        else:
            painter.setPen(QPen(QColor(15, 18, 22), self._radius * 0.55))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(self._rect)
            painter.setPen(QPen(self._color, max(2.0, self._radius * 0.35)))
            painter.drawEllipse(self._rect)
        if self._text:
            painter.setPen(QPen(QColor(255, 255, 255)))
            painter.setFont(self._font)
            painter.drawText(self._rect, Qt.AlignmentFlag.AlignCenter, self._text)


class ImageView(QGraphicsView):
    """Image view that reports clicks in original-image pixel coordinates."""

    pointClicked = Signal(float, float)
    cursorMoved = Signal(float, float)
    zoomChanged = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = None
        self._image_size: tuple[int, int] | None = None
        self._overlay_items: list[QGraphicsItem] = []
        self._has_image = False
        self._auto_fit = True
        self._fit_scale = 1.0
        self._min_scale = 0.02
        self._max_scale = 64.0
        self._panning = False
        self._last_pan_pos = None

        self.setBackgroundBrush(QColor(25, 29, 35))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setInteractive(False)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._show_placeholder()

    def _show_placeholder(self) -> None:
        self._scene.clear()
        self._overlay_items.clear()
        self._pixmap_item = None
        self._image_size = None
        self._scene.setSceneRect(QRectF(0.0, 0.0, 960.0, 560.0))
        text = self._scene.addSimpleText(
            "Open a bright-red laser-cross image to begin\n\n"
            "Calibration: the cross is detected automatically\n"
            "Enter REF1 and REF2 lengths; manual fallback is available\n"
            "Measurement: select 2 points per distance"
        )
        text.setBrush(QColor(145, 155, 168))
        text.setPos(165.0, 210.0)

    @property
    def image_size(self) -> tuple[int, int] | None:
        return self._image_size

    def set_image(self, image) -> None:
        self._scene.clear()
        self._overlay_items.clear()
        width = image.width()
        height = image.height()
        self._image_size = (width, height)
        pixmap = QPixmap.fromImage(image)
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._pixmap_item.setZValue(0)
        self._scene.setSceneRect(QRectF(0.0, 0.0, float(width), float(height)))
        self._has_image = True
        self._auto_fit = True
        self._fit_scale = 1.0
        self._apply_fit()

    def clear_overlays(self) -> None:
        for item in self._overlay_items:
            if item.scene() is self._scene:
                self._scene.removeItem(item)
        self._overlay_items.clear()

    def add_overlay_item(self, item: QGraphicsItem) -> QGraphicsItem:
        item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self._scene.addItem(item)
        self._overlay_items.append(item)
        return item

    def add_overlay_line(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        rgb: tuple[int, int, int],
        width: float = 3.0,
        dashed: bool = False,
    ) -> None:
        outline_pen = QPen(QColor(10, 12, 16, 230))
        outline_pen.setWidthF(width + 2.6)
        outline_pen.setCosmetic(True)
        if dashed:
            outline_pen.setStyle(Qt.PenStyle.DashLine)
        outline = QGraphicsLineItem(p1[0], p1[1], p2[0], p2[1])
        outline.setPen(outline_pen)
        outline.setZValue(4)
        self.add_overlay_item(outline)

        pen = QPen(qt_color(rgb))
        pen.setWidthF(width)
        pen.setCosmetic(True)
        if dashed:
            pen.setStyle(Qt.PenStyle.DashLine)
        line = QGraphicsLineItem(p1[0], p1[1], p2[0], p2[1])
        line.setPen(pen)
        line.setZValue(5)
        self.add_overlay_item(line)

    def add_overlay_marker(
        self,
        point: tuple[float, float],
        rgb: tuple[int, int, int],
        text: str = "",
        radius: float = 9.0,
        filled: bool = True,
    ) -> None:
        marker = MarkerItem(text, qt_color(rgb), radius=radius, filled=filled)
        marker.setPos(point[0], point[1])
        self.add_overlay_item(marker)

    def add_overlay_label(
        self,
        text: str,
        anchor: tuple[float, float],
        rgb: tuple[int, int, int],
        offset: QPointF | None = None,
    ) -> None:
        label = LabelItem(text, qt_color(rgb), offset=offset)
        label.setPos(anchor[0], anchor[1])
        self.add_overlay_item(label)

    def _apply_fit(self) -> None:
        if not self._has_image:
            return
        self.resetTransform()
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        scale = float(self.transform().m11())
        if scale <= 0.0:
            return
        self._fit_scale = scale
        self._min_scale = min(0.02, scale * 0.25)
        self._max_scale = max(64.0, scale * 4.0)
        self.zoomChanged.emit(scale)

    def fit_to_window(self) -> None:
        self._auto_fit = True
        self._apply_fit()

    def view_to_image(self, view_pos) -> tuple[float, float] | None:
        if self._pixmap_item is None or self._image_size is None:
            return None
        scene_pos = self.mapToScene(view_pos)
        item_pos = self._pixmap_item.mapFromScene(scene_pos)
        return (float(item_pos.x()), float(item_pos.y()))

    def image_to_view(self, point: tuple[float, float]):
        if self._pixmap_item is None:
            return None
        scene_point = self._pixmap_item.mapToScene(QPointF(point[0], point[1]))
        return self.mapFromScene(scene_point)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._auto_fit and self._has_image:
            self._apply_fit()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self._auto_fit and self._has_image:
            self._apply_fit()

    def wheelEvent(self, event) -> None:  # noqa: N802
        if not self._has_image:
            event.ignore()
            return
        delta = event.angleDelta().y()
        if delta == 0:
            event.ignore()
            return
        current = float(self.transform().m11())
        factor = 1.25 ** (delta / 120.0)
        target = max(self._min_scale, min(self._max_scale, current * factor))
        if target <= 0.0 or current <= 0.0:
            event.ignore()
            return
        view_pos = event.position().toPoint()
        scene_before = self.mapToScene(view_pos)
        self._auto_fit = False
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.scale(target / current, target / current)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        view_after = self.mapFromScene(scene_before)
        delta = view_after - view_pos
        hbar = self.horizontalScrollBar()
        vbar = self.verticalScrollBar()
        hbar.setValue(hbar.value() + delta.x())
        vbar.setValue(vbar.value() + delta.y())
        self.zoomChanged.emit(float(self.transform().m11()))
        event.accept()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        pos = event.position().toPoint()
        if event.button() == Qt.MouseButton.MiddleButton and self._has_image:
            self._panning = True
            self._last_pan_pos = pos
            self._auto_fit = False
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._has_image:
            mapped = self.view_to_image(pos)
            if mapped is not None and self._image_size is not None:
                width, height = self._image_size
                if 0.0 <= mapped[0] < width and 0.0 <= mapped[1] < height:
                    self.pointClicked.emit(mapped[0], mapped[1])
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position().toPoint()
        if self._panning and self._last_pan_pos is not None:
            delta = pos - self._last_pan_pos
            self._last_pan_pos = pos
            hbar = self.horizontalScrollBar()
            vbar = self.verticalScrollBar()
            hbar.setValue(hbar.value() - delta.x())
            vbar.setValue(vbar.value() - delta.y())
            event.accept()
            return
        if self._has_image:
            mapped = self.view_to_image(pos)
            if mapped is not None:
                self.cursorMoved.emit(mapped[0], mapped[1])
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.MiddleButton and self._panning:
            self._panning = False
            self._last_pan_pos = None
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self.cursorMoved.emit(-1.0, -1.0)
        super().leaveEvent(event)
