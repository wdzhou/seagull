"""Reusable pieces of the window."""

import math

from PySide6.QtCore import QEvent, QPointF, QRectF, QSizeF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget


class PhotoView(QWidget):
    """Shows the photo, fitted or zoomed, with optional level grid, focus boxes
    and a graduated filter to drag.

    Zoom is display pixels per photo pixel, so 1.0 is true 100%, also on Retina
    screens. The image drawn may be smaller than the photo; `full_size` says how
    large the photo really is.
    """

    zoomed = Signal()
    filter_moved = Signal(float, float)  # new line position, as fractions of the photo
    filter_turned = Signal(float)  # new angle in degrees
    HANDLE = 110  # distance from the filter's centre to its turning handle
    REACH = 10  # how near the mouse must be to grab something
    GRID = 8
    MARGIN = 16
    MAX_ZOOM = 8.0
    LEVELS = (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 360)
        self._image = QImage()
        self._full = QSizeF()
        self._message = ""
        self._grid = False
        self._focus = []
        self._zoom = None  # None fits the photo to the window
        self._centre = QPointF(0.5, 0.5)  # photo position at the middle, as fractions
        self._drag = None
        self._filter = None
        self._filter_drag = None  # "move", "turn" or None
        self._grab_offset = QPointF()
        self.setMouseTracking(True)

    # --- content ----------------------------------------------------------

    def set_image(self, image: QImage, full_size):
        self._image, self._message = image, ""
        self._full = QSizeF(*full_size)
        self._settle()

    def swap_image(self, image: QImage):
        """Change to another resolution of the same photo."""
        self._image = image
        self.update()

    def set_message(self, text: str):
        self._image, self._message = QImage(), text
        self.update()

    def set_grid(self, visible: bool):
        self._grid = visible
        self.update()

    def set_focus_boxes(self, boxes):
        """Boxes as QRectF in fractions of the photo."""
        self._focus = boxes
        self.update()

    # --- graduated filter -------------------------------------------------

    def set_filter(self, gnd):
        """Show the guides of a filter (a `steps.Gnd`), or none."""
        self._filter = gnd
        self.update()

    def _filter_centre(self):
        target = self._target()
        return QPointF(
            target.left() + self._filter.x * target.width(),
            target.top() + self._filter.y * target.height(),
        )

    def _filter_directions(self):
        """Unit vectors along the line and towards the dark side."""
        theta = math.radians(self._filter.angle)
        cos, sin = math.cos(theta), math.sin(theta)
        return QPointF(cos, sin), QPointF(sin, -cos)

    def _filter_part_at(self, position):
        if self._filter is None or self._image.isNull():
            return None
        along, dark = self._filter_directions()
        offset = position - self._filter_centre()
        handle = offset - along * self.HANDLE
        if math.hypot(handle.x(), handle.y()) <= self.REACH:
            return "turn"
        return "move" if abs(QPointF.dotProduct(offset, dark)) <= self.REACH else None

    def _drag_filter(self, position):
        if self._filter_drag == "move":
            at = self._to_photo(position - self._grab_offset)
            self.filter_moved.emit(min(max(at.x(), 0), 1), min(max(at.y(), 0), 1))
        else:
            offset = position - self._filter_centre()
            self.filter_turned.emit(math.degrees(math.atan2(offset.y(), offset.x())))

    def _paint_filter(self, painter, target):
        along, dark = self._filter_directions()
        centre = self._filter_centre()
        half = self._filter.softness / 200 * min(target.width(), target.height())
        reach = along * (target.width() + target.height())
        painter.save()
        painter.setClipRect(target)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for shift, style in ((0, Qt.PenStyle.SolidLine), (half, Qt.PenStyle.DashLine),
                             (-half, Qt.PenStyle.DashLine)):
            middle = centre + dark * shift
            for colour, width in ((QColor(0, 0, 0, 120), 3), (QColor(255, 255, 255, 220), 1)):
                painter.setPen(QPen(colour, width, style))
                painter.drawLine(middle - reach, middle + reach)
        painter.setPen(QPen(QColor(0, 0, 0, 160), 1))
        painter.setBrush(QColor(255, 255, 255))
        painter.drawEllipse(centre, 5, 5)
        painter.setBrush(QColor(255, 190, 60))
        painter.drawEllipse(centre + along * self.HANDLE, 6, 6)
        painter.restore()

    # --- zoom -------------------------------------------------------------

    @property
    def is_fitted(self) -> bool:
        return self._zoom is None

    @property
    def zoom(self) -> float:
        if self._zoom is not None:
            return self._zoom
        if self._full.isEmpty():
            return 1.0
        ratio = self.devicePixelRatioF()
        return min(
            max(1, self.width() - 2 * self.MARGIN) * ratio / self._full.width(),
            max(1, self.height() - 2 * self.MARGIN) * ratio / self._full.height(),
        )

    def fit(self):
        self._zoom, self._centre = None, QPointF(0.5, 0.5)
        self._settle()

    def zoom_in(self):
        self.zoom_to(next((z for z in self.LEVELS if z > self.zoom * 1.01), self.MAX_ZOOM))

    def zoom_out(self):
        smaller = [z for z in self.LEVELS if z < self.zoom * 0.99]
        self.zoom_to(smaller[-1] if smaller else 0)

    def zoom_to(self, zoom, anchor=None, centre=None):
        """Zoom, keeping the photo under `anchor` still, or centring on `centre`.

        Zooming out to or past the fitted size returns to fitting the window.
        """
        if self._image.isNull():
            return
        anchor = anchor or QPointF(self.rect().center())
        before = self._to_photo(anchor)
        previous, self._zoom = self._zoom, None
        fitted = self.zoom
        self._zoom = previous
        if zoom <= fitted:
            self.fit()
            return
        self._zoom = min(zoom, self.MAX_ZOOM)
        if centre is not None:
            self._centre = QPointF(centre)
        else:
            self._centre += before - self._to_photo(anchor)
        self._settle()

    def _settle(self):
        """Keep the photo filling the view where it can, then redraw."""
        size = self._drawn_size()
        if not size.isEmpty():
            self._centre = QPointF(
                self._limit(self._centre.x(), self.width(), size.width()),
                self._limit(self._centre.y(), self.height(), size.height()),
            )
        self.update()
        self.zoomed.emit()

    @staticmethod
    def _limit(centre, view, drawn):
        half = view / drawn / 2
        return 0.5 if half >= 0.5 else min(max(centre, half), 1 - half)

    def _drawn_size(self):
        return self._full * (self.zoom / self.devicePixelRatioF())

    def _target(self):
        size = self._drawn_size()
        middle = QRectF(self.rect()).center()
        return QRectF(
            middle.x() - self._centre.x() * size.width(),
            middle.y() - self._centre.y() * size.height(),
            size.width(), size.height(),
        )

    def _to_photo(self, position):
        target = self._target()
        return QPointF(
            (position.x() - target.left()) / target.width(),
            (position.y() - target.top()) / target.height(),
        )

    def _pan(self, delta):
        size = self._drawn_size()
        self._centre -= QPointF(delta.x() / size.width(), delta.y() / size.height())
        self._settle()

    # --- events -----------------------------------------------------------

    def event(self, event):
        if event.type() == QEvent.Type.NativeGesture and not self._image.isNull():
            if event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
                self.zoom_to(self.zoom * (1 + event.value()), event.position())
                return True
        return super().event(event)

    def wheelEvent(self, event):
        if self._image.isNull():
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier or event.pixelDelta().isNull():
            steps = event.angleDelta().y() / 120
            self.zoom_to(self.zoom * 1.25**steps, event.position())
        elif not self.is_fitted:
            self._pan(QPointF(event.pixelDelta()))

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._filter_drag = self._filter_part_at(event.position())
        if self._filter_drag:
            self._grab_offset = event.position() - self._filter_centre()
        elif not self.is_fitted:
            self._drag = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self._filter_drag:
            self._drag_filter(event.position())
        elif self._drag is not None:
            self._pan(event.position() - self._drag)
            self._drag = event.position()
        else:
            shape = {"move": Qt.CursorShape.SizeAllCursor, "turn": Qt.CursorShape.PointingHandCursor}
            part = self._filter_part_at(event.position())
            self.setCursor(shape[part]) if part else self.unsetCursor()

    def mouseReleaseEvent(self, _event):
        self._drag = self._filter_drag = None
        self.unsetCursor()

    def mouseDoubleClickEvent(self, event):
        if self._filter_part_at(event.position()):
            return
        if self.is_fitted:
            self.zoom_to(1.0, event.position())
        else:
            self.fit()

    def resizeEvent(self, _event):
        self._settle()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(38, 38, 38))
        if self._image.isNull():
            painter.setPen(QColor(170, 170, 170))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._message)
            return
        target = self._target()
        # Beyond 200%, show the real pixels instead of a blur.
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.zoom <= 2)
        painter.drawImage(target, self._image)
        if self._grid:
            painter.setPen(QPen(QColor(255, 255, 255, 110), 1))
            for i in range(1, self.GRID):
                x = target.left() + target.width() * i / self.GRID
                y = target.top() + target.height() * i / self.GRID
                painter.drawLine(QPointF(x, target.top()), QPointF(x, target.bottom()))
                painter.drawLine(QPointF(target.left(), y), QPointF(target.right(), y))
        if self._filter is not None:
            self._paint_filter(painter, target)
        for box in self._focus:
            outline = QRectF(
                target.left() + box.left() * target.width(),
                target.top() + box.top() * target.height(),
                box.width() * target.width(), box.height() * target.height(),
            )
            # A dark edge keeps the box visible on any background.
            for colour, width in ((QColor(0, 0, 0, 160), 4), (QColor(255, 60, 60), 2)):
                painter.setPen(QPen(colour, width))
                painter.drawRect(outline)
                painter.drawPoint(outline.center())


class _ResetSlider(QSlider):
    default = 0

    def mouseDoubleClickEvent(self, _event):
        self.setValue(self.default)


class SliderRow(QWidget):
    """A labelled slider tied to a number box. Double-click the slider to reset it."""

    changed = Signal(float)
    active = Signal(bool)  # True while the slider is being dragged

    def __init__(self, label, low, high, step, suffix, default=0):
        super().__init__()
        self._step = step
        self._slider = _ResetSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(round(low / step), round(high / step))
        self._slider.default = round(default / step)
        self._box = QDoubleSpinBox()
        self._box.setRange(low, high)
        self._box.setDecimals(0 if step >= 1 else 2)
        self._box.setSingleStep(step)
        self._box.setSuffix(suffix)
        self._box.setKeyboardTracking(False)

        header = QHBoxLayout()
        header.addWidget(QLabel(label))
        header.addStretch()
        header.addWidget(self._box)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(header)
        layout.addWidget(self._slider)

        self._slider.valueChanged.connect(self._commit)
        self._slider.sliderPressed.connect(lambda: self.active.emit(True))
        self._slider.sliderReleased.connect(lambda: self.active.emit(False))
        self._box.valueChanged.connect(lambda value: self._commit(round(value / self._step)))

    def _commit(self, ticks):
        value = round(ticks * self._step, 2)
        self.set_value(value)
        self.changed.emit(value)

    def set_value(self, value):
        """Move both controls without announcing a change."""
        for control, position in ((self._slider, round(value / self._step)), (self._box, value)):
            control.blockSignals(True)
            control.setValue(position)
            control.blockSignals(False)
