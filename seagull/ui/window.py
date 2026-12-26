"""The editor window. All image work happens in seagull.core, on worker threads."""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, QSettings, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QAction, QImage, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
    QScrollArea, QSpinBox, QVBoxLayout, QWidget,
)

from ..core.edits import Edits
from ..core.output import develop, export
from ..core.raw import RAW_EXTENSIONS, STACK_SUFFIX, Photo, bare_name
from ..core.reference import load_picture, suggest
from ..core.looks import available_looks
from ..core.sidecar import SidecarError, load_edits, save_edits
from ..core.stack import create_stack, load_photo
from ..core.steps import Exposure, Gnd, HighlightsShadows, Look, Rotate, Sharpen
from .widgets import PhotoView, SliderRow

PREVIEW_LONG_EDGE = 2400
SAVE_DELAY_MS = 500
DETAIL_DELAY_MS = 150
OPENABLE = (*RAW_EXTENSIONS, STACK_SUFFIX)


class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)


class _Job(QRunnable):
    def __init__(self, work, on_done, on_failed):
        super().__init__()
        self._work = work
        self.signals = _Signals()
        self.signals.done.connect(on_done, Qt.ConnectionType.QueuedConnection)
        self.signals.failed.connect(on_failed, Qt.ConnectionType.QueuedConnection)

    def run(self):
        try:
            result = self._work()
        except Exception as exc:
            self.signals.failed.emit(str(exc))
        else:
            self.signals.done.emit(result)


def shrink(pixels, long_edge):
    height, width = pixels.shape[:2]
    scale = long_edge / max(height, width)
    if scale >= 1:
        return pixels
    size = (round(width * scale), round(height * scale))
    return cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)


def render_preview(pixels, edits, scale=1.0, marked=False) -> QImage:
    rgb = develop(pixels, edits, np.uint8, scale, marked)
    height, width = rgb.shape[:2]
    return QImage(rgb.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()


class MainWindow(QMainWindow):
    _stack_progress = Signal(int, str)  # load id and what is happening

    def __init__(self):
        super().__init__()
        self.photo: Photo | None = None
        self.edits = Edits()
        self._preview = None
        self._sidecar_ok = True
        self._load_id = 0
        self._loading = False
        self._rendering = False
        self._stale = False
        self._preview_image = None
        self._detail_image = None  # full size; None until rendered for these edits
        self._detail_rendering = False
        self._exporting = False
        self._matching = False
        self._jobs = set()
        self._pool = QThreadPool(self)
        self._save_timer = QTimer(self, singleShot=True, interval=SAVE_DELAY_MS)
        self._save_timer.timeout.connect(self._save)
        self._detail_timer = QTimer(self, singleShot=True, interval=DETAIL_DELAY_MS)
        self._detail_timer.timeout.connect(self._render_detail)

        self.setWindowTitle("Seagull")
        self.resize(1280, 820)
        self.setAcceptDrops(True)
        self._build_ui()
        self._build_menu()
        self.view.set_message("Open a raw photo (⌘O), or drop one here")
        self._refresh_controls()

    # --- layout -----------------------------------------------------------

    def _build_ui(self):
        self.view = PhotoView()
        self.exposure = SliderRow("Exposure", -Exposure.LIMIT, Exposure.LIMIT, 0.05, " EV")
        self.straighten = SliderRow("Straighten", -Rotate.LIMIT, Rotate.LIMIT, Rotate.STEP, "°")
        self.left_button = QPushButton("⟲ 90°")
        self.right_button = QPushButton("⟳ 90°")
        self.tone = QComboBox()
        self.tone.addItem("Standard", "standard")
        self.tone.addItem("Linear (no curve)", "linear")
        self.look = QComboBox()
        self.look.addItem("None", Look.NONE)
        for name in available_looks():
            self.look.addItem(name, name)
        self.highlights = SliderRow("Highlights", *HighlightsShadows.HIGHLIGHTS_RANGE, 0.05, " EV")
        self.shadows = SliderRow("Shadows", *HighlightsShadows.SHADOWS_RANGE, 0.05, " EV")
        self.gnd_stops = SliderRow("Split GND", 0, Gnd.MAX_STOPS, 0.05, " stops")
        self.gnd_softness = SliderRow("GND softness", 0, 100, 1, " %", default=Gnd.softness)
        self.gnd_angle = SliderRow("GND angle", -180, 180, 0.5, "°")
        self.gnd_guides = QCheckBox("Show GND line (drag it on the photo)")
        self.gnd_guides.setChecked(True)
        self.marks_toggle = QCheckBox("Show highlights and shadows")
        self.marks_note = QLabel("Red: highlights. Blue: shadows.\nSolid color: no detail left.")
        self.strength = SliderRow("Look strength", 0, 100, 1, " %", default=100)
        self.export_size = QSpinBox()
        self.export_size.setRange(0, 100_000)
        self.export_size.setSingleStep(100)
        self.export_size.setSpecialValueText("Full size")
        self.export_size.setSuffix(" px")
        self.export_size.setKeyboardTracking(False)
        self.export_size.setToolTip("Length of the longer side. 0 is full size.")
        self.sharpen_amount = SliderRow("Sharpening", 0, Sharpen.MAX_AMOUNT, 1, " %")
        self.sharpen_radius = SliderRow(
            "Sharpening radius", *Sharpen.RADIUS_RANGE, 0.1, " px", default=Sharpen.radius)
        self.sharpen_masking = SliderRow(
            "Edges only", 0, 100, 1, " %", default=Sharpen.masking)
        self.match_button = QPushButton("Match a reference picture…")
        self.match_note = QLabel()
        self.match_note.setWordWrap(True)
        self.focus_toggle = QCheckBox("Show focus point")
        self.focus_note = QLabel("Not recorded for this photo")
        self.out_button = QPushButton("−")
        self.in_button = QPushButton("+")
        self.fit_button = QPushButton("Fit")
        self.actual_button = QPushButton("100%")
        self.zoom_label = QLabel()
        self.reset_button = QPushButton("Reset all")
        self.export_button = QPushButton("Export…")
        self.info = QLabel()
        self.info.setWordWrap(True)

        self.exposure.changed.connect(lambda v: self._change("exposure", ev=v))
        self.straighten.changed.connect(lambda v: self._change("rotate", angle=v))
        self.straighten.active.connect(self.view.set_grid)
        self.left_button.clicked.connect(lambda: self._turn(-1))
        self.right_button.clicked.connect(lambda: self._turn(1))
        self.tone.activated.connect(lambda _: self._change("tone", curve=self.tone.currentData()))
        self.look.activated.connect(lambda _: self._change("look", name=self.look.currentData()))
        self.strength.changed.connect(lambda v: self._change("look", strength=v))
        self.highlights.changed.connect(lambda v: self._change("highlights_shadows", highlights=v))
        self.shadows.changed.connect(lambda v: self._change("highlights_shadows", shadows=v))
        self.gnd_stops.changed.connect(lambda v: self._change("gnd", stops=v))
        self.gnd_softness.changed.connect(lambda v: self._change("gnd", softness=v))
        self.gnd_angle.changed.connect(lambda v: self._change("gnd", angle=v))
        self.view.filter_moved.connect(lambda x, y: self._change("gnd", x=x, y=y))
        self.view.filter_turned.connect(lambda v: self._change("gnd", angle=round(v * 2) / 2))
        self.export_size.valueChanged.connect(lambda v: self._change("resize", long_edge=v))
        self.sharpen_amount.changed.connect(lambda v: self._change("sharpen", amount=v))
        self.sharpen_radius.changed.connect(lambda v: self._change("sharpen", radius=v))
        self.sharpen_masking.changed.connect(lambda v: self._change("sharpen", masking=v))
        self.match_button.clicked.connect(self.choose_reference)
        self._stack_progress.connect(self._show_stack_progress)
        self.gnd_guides.toggled.connect(lambda _: self._refresh_filter())
        self.marks_toggle.toggled.connect(self._marks_changed)
        self.focus_toggle.toggled.connect(lambda _: self._refresh_focus())
        self.out_button.clicked.connect(self.view.zoom_out)
        self.in_button.clicked.connect(self.view.zoom_in)
        self.fit_button.clicked.connect(self.view.fit)
        self.actual_button.clicked.connect(self._zoom_actual)
        self.view.zoomed.connect(self._zoom_changed)
        self.reset_button.clicked.connect(lambda: self._set_edits(Edits()))
        self.export_button.clicked.connect(self.choose_export)

        turns = QHBoxLayout()
        turns.addWidget(self.left_button)
        turns.addWidget(self.right_button)
        tone_row = QHBoxLayout()
        tone_row.addWidget(QLabel("Tone"))
        tone_row.addWidget(self.tone, 1)
        look_row = QHBoxLayout()
        look_row.addWidget(QLabel("Look"))
        look_row.addWidget(self.look, 1)
        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Export size, longer side"))
        size_row.addStretch()
        size_row.addWidget(self.export_size)
        zoom_row = QHBoxLayout()
        for button in (self.out_button, self.in_button, self.fit_button, self.actual_button):
            button.setMinimumWidth(0)
            zoom_row.addWidget(button)
        zoom_title = QHBoxLayout()
        zoom_title.addWidget(QLabel("Zoom"))
        zoom_title.addStretch()
        zoom_title.addWidget(self.zoom_label)
        view_box = QVBoxLayout()
        view_box.setSpacing(6)
        view_box.addLayout(zoom_title)
        view_box.addLayout(zoom_row)
        view_box.addWidget(self.focus_toggle)
        view_box.addWidget(self.focus_note)
        view_box.addWidget(self.marks_toggle)
        view_box.addWidget(self.marks_note)

        self.controls = QWidget()
        column = QVBoxLayout(self.controls)
        column.setContentsMargins(0, 0, 12, 0)  # room for the scroll bar
        column.setSpacing(14)
        column.addLayout(view_box)
        column.addWidget(self.exposure)
        column.addWidget(self.highlights)
        column.addWidget(self.shadows)
        column.addLayout(tone_row)
        column.addLayout(look_row)
        column.addWidget(self.strength)
        column.addWidget(self.gnd_stops)
        column.addWidget(self.gnd_softness)
        column.addWidget(self.gnd_angle)
        column.addWidget(self.gnd_guides)
        column.addWidget(self.straighten)
        column.addLayout(turns)
        column.addLayout(size_row)
        column.addWidget(self.sharpen_amount)
        column.addWidget(self.sharpen_radius)
        column.addWidget(self.sharpen_masking)
        column.addWidget(self.match_button)
        column.addWidget(self.match_note)
        column.addWidget(self.reset_button)
        column.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(self.controls)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        panel = QWidget()
        panel.setFixedWidth(300)
        side = QVBoxLayout(panel)
        side.setSpacing(16)
        side.addWidget(self.info)
        side.addWidget(scroll, 1)
        side.addWidget(self.export_button)

        root = QWidget()
        row = QHBoxLayout(root)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self.view, 1)
        row.addWidget(panel)
        self.setCentralWidget(root)
        self.statusBar()

    def _build_menu(self):
        def action(menu, text, shortcut, slot):
            item = QAction(text, self)
            item.setShortcut(QKeySequence(shortcut))
            item.triggered.connect(lambda: slot())
            menu.addAction(item)
            return item

        file_menu = self.menuBar().addMenu("File")
        action(file_menu, "Open…", "Ctrl+O", self.choose_photo)  # Ctrl is ⌘ on macOS
        self.stack_action = action(file_menu, "Stack Burst…", "Ctrl+B", self.choose_burst)
        self.export_action = action(file_menu, "Export…", "Ctrl+E", self.choose_export)
        photo_menu = self.menuBar().addMenu("Photo")
        view_menu = self.menuBar().addMenu("View")
        self.photo_actions = [
            action(view_menu, "Zoom In", "Ctrl+=", self.view.zoom_in),
            action(view_menu, "Zoom Out", "Ctrl+-", self.view.zoom_out),
            action(view_menu, "Fit", "Ctrl+0", self.view.fit),
            action(view_menu, "100%", "Ctrl+1", self._zoom_actual),
            action(view_menu, "Show Focus Point", "F", self.focus_toggle.toggle),
            action(view_menu, "Show Highlights and Shadows", "J", self.marks_toggle.toggle),
            action(photo_menu, "Rotate Left", "Ctrl+[", lambda: self._turn(-1)),
            action(photo_menu, "Rotate Right", "Ctrl+]", lambda: self._turn(1)),
        ]

    def _refresh_controls(self):
        ready = self.photo is not None and not self._loading
        self.controls.setEnabled(ready)
        self.export_button.setEnabled(ready and not self._exporting)
        self.export_action.setEnabled(ready and not self._exporting)
        for item in self.photo_actions:
            item.setEnabled(ready)
        self.exposure.set_value(self.edits.exposure.ev)
        self.straighten.set_value(self.edits.rotate.angle)
        self.highlights.set_value(self.edits.highlights_shadows.highlights)
        self.shadows.set_value(self.edits.highlights_shadows.shadows)
        gnd = self.edits.gnd
        self.gnd_stops.set_value(gnd.stops)
        self.gnd_softness.set_value(gnd.softness)
        self.gnd_angle.set_value(gnd.angle)
        for control in (self.gnd_softness, self.gnd_angle, self.gnd_guides):
            control.setEnabled(gnd.stops > 0)
        self.export_size.blockSignals(True)
        self.export_size.setValue(self.edits.resize.long_edge)
        self.export_size.blockSignals(False)
        sharpen = self.edits.sharpen
        self.sharpen_amount.set_value(sharpen.amount)
        self.sharpen_radius.set_value(sharpen.radius)
        self.sharpen_masking.set_value(sharpen.masking)
        for control in (self.sharpen_radius, self.sharpen_masking):
            control.setEnabled(sharpen.amount > 0)
        self.match_button.setEnabled(not self._matching)
        self.match_note.setVisible(bool(self.match_note.text()))
        self._refresh_filter()
        self.marks_note.setVisible(self.marks_toggle.isChecked())
        self.tone.setCurrentIndex(self.tone.findData(self.edits.tone.curve))
        self.look.setCurrentIndex(self.look.findData(self.edits.look.name))
        self.strength.set_value(self.edits.look.strength)
        self.strength.setEnabled(self.edits.look.name != Look.NONE)
        self._refresh_focus()

    # --- overlays ---------------------------------------------------------

    def _refresh_filter(self):
        shown = self.photo is not None and self.gnd_guides.isChecked() and self.edits.gnd.stops > 0
        self.view.set_filter(self.edits.gnd if shown else None)

    def _marks_changed(self, shown):
        self.marks_note.setVisible(shown)
        if self.photo is not None and not self._loading:
            self._render()

    # --- zoom and focus point ---------------------------------------------

    def _focus_boxes(self):
        """The camera's focus areas, moved to where rotation has put them."""
        height, width = self.photo.pixels.shape[:2]
        rotate = self.edits.rotate
        out_w, out_h = rotate.output_size(width, height)
        boxes = []
        for area in self.photo.focus:
            x, y = rotate.map_point(area.x, area.y, width, height)
            w, h = area.width * width, area.height * height
            if rotate.quarter_turns % 2:
                w, h = h, w
            w, h = w / out_w, h / out_h
            boxes.append(QRectF(x - w / 2, y - h / 2, w, h))
        return boxes

    def _refresh_focus(self):
        recorded = self.photo is not None and bool(self.photo.focus)
        shown = self.focus_toggle.isChecked()
        self.view.set_focus_boxes(self._focus_boxes() if shown and recorded else [])
        self.focus_note.setVisible(shown and self.photo is not None and not recorded)

    def _zoom_actual(self):
        """Go to 100%, on the focus point when it is being shown."""
        centre = None
        if self.focus_toggle.isChecked() and self.photo is not None and self.photo.focus:
            boxes = self._focus_boxes()
            centre = sum((b.center() for b in boxes), QPointF()) / len(boxes)
        self.view.zoom_to(1.0, centre=centre)

    def _zoom_changed(self):
        percent = f"{self.view.zoom * 100:.0f}%"
        self.zoom_label.setText(f"Fit ({percent})" if self.view.is_fitted else percent)
        self._show_best()

    def _needs_detail(self):
        """Whether the zoom shows more than the reduced preview holds."""
        if self.photo is None or self._loading or self._preview_image is None:
            return False
        height, width = self.photo.pixels.shape[:2]
        full = max(self.edits.output_size(width, height))
        shown = max(self._preview_image.width(), self._preview_image.height())
        # Sharpening is judged at 100%, so there it is worked out from the full photo.
        exact = self.edits.sharpen.amount > 0 and self.view.zoom > 0.95
        return exact or self.view.zoom > shown / full * 1.05

    def _show_best(self):
        """Show the full-size render when zoomed in, asking for it if there is none."""
        if self._preview_image is None:
            return
        detail = self._needs_detail()
        if detail and self._detail_image is None:
            self._detail_timer.start()
        self.view.swap_image(self._detail_image if detail and self._detail_image
                             else self._preview_image)

    # --- background work --------------------------------------------------

    def _run(self, work, on_done, on_failed):
        def finish(callback):
            def slot(result):
                self._jobs.discard(job)
                callback(result)
            return slot

        job = _Job(work, finish(on_done), finish(on_failed))
        job.setAutoDelete(False)
        self._jobs.add(job)
        self._pool.start(job)

    # --- opening ----------------------------------------------------------

    def choose_photo(self):
        patterns = " ".join(f"*{e} *{e.upper()}" for e in OPENABLE)
        folder = QSettings().value("open_folder", str(Path.home() / "Pictures"))
        path, _ = QFileDialog.getOpenFileName(self, "Open Photo", folder, f"Photos ({patterns})")
        if path:
            self.open_photo(path)

    def open_photo(self, path):
        path = Path(path)
        self._flush_save()
        self._load_id += 1
        load_id = self._load_id
        self._loading = True
        self._preview_image = self._detail_image = None
        self.match_note.clear()
        self._refresh_controls()
        self.view.set_message(f"Opening {path.name}…")

        def work():
            photo = load_photo(path)
            try:
                edits, problem = load_edits(path), None
            except SidecarError as exc:
                edits, problem = Edits(), str(exc)
            return photo, shrink(photo.pixels, PREVIEW_LONG_EDGE), edits, problem

        def done(result):
            if load_id != self._load_id:
                return  # another photo was opened meanwhile
            self._loading = False
            self.photo, self._preview, self.edits, problem = result
            self._sidecar_ok = problem is None
            QSettings().setValue("open_folder", str(path.parent))
            self.setWindowTitle(f"{path.name} — Seagull")
            height, width = self.photo.pixels.shape[:2]
            frames = f"  ·  {self.photo.frames} frames stacked" if self.photo.frames > 1 else ""
            self.info.setText(
                f"{path.name}\n{self.photo.metadata.summary}\n{width} × {height}{frames}")
            self._refresh_controls()
            self.view.fit()
            self._render()
            if problem:
                QMessageBox.warning(
                    self, "Saved edits not used",
                    f"{problem}\n\nThat file is left alone, so changes to this photo "
                    "will not be saved. You can still export.",
                )

        def failed(message):
            if load_id != self._load_id:
                return
            self._loading = False
            self.photo = self._preview = None
            self.edits = Edits()
            self.setWindowTitle("Seagull")
            self.info.clear()
            self._refresh_controls()
            self.view.set_message(message)

        self._run(work, done, failed)

    # --- stacking a burst -------------------------------------------------

    def choose_burst(self):
        patterns = " ".join(f"*{e} *{e.upper()}" for e in RAW_EXTENSIONS)
        folder = QSettings().value("open_folder", str(Path.home() / "Pictures"))
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Choose All Frames of One Burst", folder, f"Raw photos ({patterns})")
        if paths:
            self.stack_burst(paths)

    def stack_burst(self, paths):
        """Combine the photos into a new file beside them, and open it."""
        self._flush_save()
        self._load_id += 1
        load_id = self._load_id
        self._loading = True
        self.stack_action.setEnabled(False)
        self._refresh_controls()
        self.view.set_message("Stacking…")

        def done(result):
            self.stack_action.setEnabled(True)
            left_out = ", ".join(result.left_out)
            if load_id == self._load_id:
                self.open_photo(result.path)
            text = f"Stacked {result.used} frames as {result.path.name}"
            self.statusBar().showMessage(text, 15000)
            if left_out:
                QMessageBox.information(
                    self, "Some frames were left out",
                    f"{text}.\n\nThese could not be aligned: {left_out}")

        def failed(message):
            self.stack_action.setEnabled(True)
            if load_id == self._load_id:
                self._loading = False
                self._refresh_controls()
                if self.photo is not None:
                    self._render()  # back to the photo that was open
                else:
                    self.view.set_message("Open a raw photo (⌘O), or drop one here")
            QMessageBox.warning(self, "Cannot stack these photos", message)

        self._run(
            lambda: create_stack(paths, lambda text: self._stack_progress.emit(load_id, text)),
            done, failed,
        )

    def _show_stack_progress(self, load_id, text):
        if load_id == self._load_id and self._loading:
            self.view.set_message(text)

    # --- sharpening like a reference ---------------------------------------

    def choose_reference(self):
        folder = QSettings().value("reference_folder", str(Path.home() / "Pictures"))
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a Picture Whose Sharpness You Like", folder,
            "Pictures (*.jpg *.jpeg *.png *.tif *.tiff *.webp *.JPG *.JPEG *.PNG *.TIF *.TIFF)")
        if path:
            QSettings().setValue("reference_folder", str(Path(path).parent))
            self.match_reference(path)

    def match_reference(self, path):
        """Set export size and sharpening so the photo looks as sharp as the picture."""
        path = Path(path)
        load_id, pixels, edits = self._load_id, self.photo.pixels, self.edits
        self._matching = True
        self.match_note.setText(f"Studying {path.name}…")
        self._refresh_controls()

        def work():
            reference = load_picture(path)
            height, width = pixels.shape[:2]
            size, edge = max(edits.output_size(width, height)), max(reference.shape)
            # Sharpness is only comparable at a similar size, so a full-size export
            # takes over the size of a smaller reference.
            shrinking = edits.resize.long_edge == 0 and edge < size
            resize = replace(edits.resize, long_edge=edge) if shrinking else edits.resize
            plain = replace(edits, resize=resize, sharpen=Sharpen())
            return resize, suggest(develop(pixels, plain, np.uint8), reference)

        def done(result):
            self._matching = False
            if load_id != self._load_id:
                self._refresh_controls()
                return
            resize, suggestion = result
            if suggestion.already_sharper:
                note = f"This photo is already as crisp as {path.name}, so no sharpening was added."
            elif suggestion.limited:
                note = (f"{path.name} is crisper than sharpening can make this photo. "
                        "This is the strongest setting I suggest.")
            else:
                note = f"Matched to {path.name}."
            if resize != edits.resize:
                note += f" Export size set to {resize.long_edge} px, like the reference."
            self.match_note.setText(note)
            self._set_edits(replace(self.edits, resize=resize, sharpen=suggestion.sharpen))
            self._refresh_controls()

        def failed(message):
            self._matching = False
            if load_id == self._load_id:
                self.match_note.setText(message)
            self._refresh_controls()

        self._run(work, done, failed)

    def dragEnterEvent(self, event):
        if self._dropped_path(event):
            event.acceptProposedAction()

    def dropEvent(self, event):
        if path := self._dropped_path(event):
            self.open_photo(path)

    @staticmethod
    def _dropped_path(event):
        for url in event.mimeData().urls():
            if url.toLocalFile().lower().endswith(OPENABLE):
                return url.toLocalFile()
        return None

    # --- editing ----------------------------------------------------------

    def _turn(self, direction):
        """Turn the photo by 90 degrees, taking the graduated filter along."""
        turns = self.edits.rotate.quarter_turns + direction
        edits = self.edits.change("rotate", quarter_turns=turns)
        self._set_edits(replace(edits, gnd=edits.gnd.turned(direction)))

    def _change(self, key, **settings):
        self._set_edits(self.edits.change(key, **settings))

    def _set_edits(self, edits):
        if self.photo is None or self._loading or edits == self.edits:
            return
        self.edits = edits
        self._refresh_controls()
        self._render()
        if self._sidecar_ok:
            self._save_timer.start()

    def _render(self):
        """Render the preview, skipping any edits that a drag has already passed."""
        if self._rendering:
            self._stale = True
            return
        self._rendering, self._stale = True, False
        load_id, pixels, edits = self._load_id, self._preview, self.edits
        marked = self.marks_toggle.isChecked()
        height, width = self.photo.pixels.shape[:2]
        full_size = edits.output_size(width, height)
        scale = max(pixels.shape) / max(width, height)

        def show(image):
            self._preview_image, self._detail_image = image, None
            self.view.set_image(image, full_size)

        def finished(action):
            self._rendering = False
            if load_id == self._load_id:
                action()
            if self._stale and self._preview is not None and not self._loading:
                self._render()

        self._run(
            lambda: render_preview(pixels, edits, scale, marked),
            lambda image: finished(lambda: show(image)),
            lambda message: finished(lambda: self.view.set_message(message)),
        )

    def _render_detail(self):
        """Render at full size, once edits and zoom have been still for a moment.

        This runs beside the preview, so sliders stay quick meanwhile.
        """
        if self._detail_rendering or self._detail_image or not self._needs_detail():
            return
        self._detail_rendering = True
        load_id, pixels, edits = self._load_id, self.photo.pixels, self.edits
        marked = self.marks_toggle.isChecked()

        def done(image):
            self._detail_rendering = False
            current = edits == self.edits and marked == self.marks_toggle.isChecked()
            if load_id == self._load_id and current and not self._rendering:
                self._detail_image = image
            self._show_best()  # asks again if this one came too late

        def failed(message):
            self._detail_rendering = False
            self.statusBar().showMessage(f"Cannot show full detail: {message}")

        self._run(lambda: render_preview(pixels, edits, marked=marked), done, failed)

    def _save(self):
        try:
            save_edits(self.photo.path, self.edits)
        except OSError as exc:
            self.statusBar().showMessage(f"Edits not saved: {exc}")

    def _flush_save(self):
        if self._save_timer.isActive():
            self._save_timer.stop()
            self._save()

    # --- export -----------------------------------------------------------

    def choose_export(self):
        folder = QSettings().value("export_folder", str(self.photo.path.parent))
        suggested = str(Path(folder) / f"{bare_name(self.photo.path)}.jpg")
        jpeg, tiff = "JPEG, 8-bit (*.jpg)", "TIFF, 16-bit (*.tif)"
        path, chosen = QFileDialog.getSaveFileName(self, "Export", suggested, f"{jpeg};;{tiff}")
        if not path:
            return
        path = Path(path)
        if path.suffix.lower() not in (".jpg", ".jpeg", ".tif", ".tiff"):
            path = path.with_name(path.name + (".tif" if chosen == tiff else ".jpg"))
        QSettings().setValue("export_folder", str(path.parent))
        self.export_to(path)

    def export_to(self, path):
        photo, edits = self.photo, self.edits
        self._exporting = True
        self._refresh_controls()
        self.statusBar().showMessage(f"Exporting {Path(path).name}…")

        def done(result):
            self._exporting = False
            self._refresh_controls()
            self.statusBar().showMessage(f"Exported {result}", 10000)

        def failed(message):
            self._exporting = False
            self._refresh_controls()
            self.statusBar().clearMessage()
            QMessageBox.critical(self, "Export failed", message)

        self._run(lambda: export(photo, edits, path), done, failed)

    def closeEvent(self, event):
        self._flush_save()
        self._pool.waitForDone()  # let a running export finish
        super().closeEvent(event)
