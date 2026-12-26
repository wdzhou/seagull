"""Reusable pieces of the window."""

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget


class PhotoView(QWidget):
    """Shows the photo fitted to the available space, with an optional level grid."""

    GRID = 8

    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 360)
        self._image = QImage()
        self._message = ""
        self._grid = False

    def set_image(self, image: QImage):
        self._image, self._message = image, ""
        self.update()

    def set_message(self, text: str):
        self._image, self._message = QImage(), text
        self.update()

    def set_grid(self, visible: bool):
        self._grid = visible
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(38, 38, 38))
        if self._image.isNull():
            painter.setPen(QColor(170, 170, 170))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._message)
            return
        area = self.rect().adjusted(16, 16, -16, -16)
        size = self._image.size().scaled(area.size(), Qt.AspectRatioMode.KeepAspectRatio)
        target = QRectF(0, 0, size.width(), size.height())
        target.moveCenter(QRectF(area).center())
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(target, self._image)
        if self._grid:
            painter.setPen(QPen(QColor(255, 255, 255, 110), 1))
            for i in range(1, self.GRID):
                x = target.left() + target.width() * i / self.GRID
                y = target.top() + target.height() * i / self.GRID
                painter.drawLine(QPointF(x, target.top()), QPointF(x, target.bottom()))
                painter.drawLine(QPointF(target.left(), y), QPointF(target.right(), y))


class _ResetSlider(QSlider):
    def mouseDoubleClickEvent(self, _event):
        self.setValue(0)


class SliderRow(QWidget):
    """A labelled slider tied to a number box. Double-click the slider to zero it."""

    changed = Signal(float)
    active = Signal(bool)  # True while the slider is being dragged

    def __init__(self, label, limit, step, suffix):
        super().__init__()
        self._step = step
        self._slider = _ResetSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(-round(limit / step), round(limit / step))
        self._box = QDoubleSpinBox()
        self._box.setRange(-limit, limit)
        self._box.setDecimals(2)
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
