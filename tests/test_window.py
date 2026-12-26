"""Drives the real window offscreen, with the raw decoder replaced by a stub."""

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QPointF, QSettings, Qt, QThread
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from seagull.core.edits import Edits
from seagull.core.focus import FocusArea
from seagull.core.metadata import Metadata
from seagull.core.raw import Photo, RawError
from seagull.core.reference import MatchError, Suggestion
from seagull.core.sidecar import load_edits, save_edits, sidecar_path
from seagull.core.stack import Result, StackError
from seagull.core.steps import Sharpen
from seagull.ui import window as window_module


@pytest.fixture
def window(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "cfg"))
    app.setOrganizationName("SeagullTest")

    def fake_load(path):
        if "bad" in path.name:
            raise RawError("nope")
        focus = () if "manual" in path.name else (FocusArea(0.75, 0.25, 0.1, 0.1),)
        return Photo(path, np.full((40, 60, 3), 0.1, np.float32), Metadata(), focus)

    monkeypatch.setattr(window_module, "load_photo", fake_load)
    win = window_module.MainWindow()
    yield win
    win.close()


def settle(win):
    deadline = time.monotonic() + 5
    while win._jobs or win._rendering or win._detail_timer.isActive():
        assert time.monotonic() < deadline, "background work did not finish"
        QTest.qWait(5)


def test_edit_is_shown_and_saved(window, tmp_path):
    path = tmp_path / "A.NEF"
    window.open_photo(path)
    settle(window)
    before = window.view._image.pixelColor(5, 5).red()
    assert not sidecar_path(path).exists()  # just looking leaves no file behind
    window.exposure._box.setValue(1)
    window.straighten._box.setValue(-2.05)
    window.right_button.click()
    settle(window)
    assert window.view._image.pixelColor(5, 5).red() > before
    assert window.view._image.height() > window.view._image.width()
    window.close()  # must flush the pending save
    want = Edits().change("exposure", ev=1).change("rotate", angle=-2.05, quarter_turns=1)
    assert load_edits(path) == want


def test_switching_photos_keeps_edits_apart(window, tmp_path):
    a, b = tmp_path / "A.NEF", tmp_path / "B.NEF"
    save_edits(b, Edits().change("exposure", ev=-1))
    window.open_photo(a)
    settle(window)
    window.exposure._box.setValue(2)
    window.open_photo(b)
    window.exposure._box.setValue(3)  # ignored: B is still loading
    settle(window)
    assert window.edits.exposure.ev == -1 and window.exposure._box.value() == -1
    assert load_edits(a).exposure.ev == 2 and load_edits(b).exposure.ev == -1


def test_unusable_sidecar_is_never_overwritten(window, tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a))
    path = tmp_path / "A.NEF"
    sidecar_path(path).write_text("broken")
    window.open_photo(path)
    settle(window)
    window.exposure._box.setValue(1)
    window.close()
    assert warnings and sidecar_path(path).read_text() == "broken"


def test_results_arrive_on_the_window_thread(window, tmp_path, monkeypatch):
    threads = []
    show = window.view.set_image
    monkeypatch.setattr(
        window.view, "set_image",
        lambda *args: (threads.append(QThread.currentThread()), show(*args)),
    )
    window.open_photo(tmp_path / "A.NEF")
    settle(window)
    assert threads and all(t == window.thread() for t in threads)


def test_failed_open_disables_editing(window, tmp_path):
    window.open_photo(tmp_path / "A.NEF")
    settle(window)
    window.open_photo(tmp_path / "bad.NEF")
    settle(window)
    assert window.photo is None and not window.export_button.isEnabled()


def test_export(window, tmp_path):
    window.open_photo(tmp_path / "A.NEF")
    settle(window)
    window.export_to(tmp_path / "out.jpg")
    settle(window)
    assert Image.open(tmp_path / "out.jpg").size == (60, 40)
    assert window.export_button.isEnabled()


def test_look_is_applied_and_saved(window, tmp_path):
    path = tmp_path / "A.NEF"
    window.open_photo(path)
    settle(window)
    assert not window.strength.isEnabled()
    before = window.view._image.pixelColor(5, 5)
    index = window.look.findData("Fuji Velvia 50")
    window.look.setCurrentIndex(index)
    window.look.activated.emit(index)
    settle(window)
    assert window.strength.isEnabled()
    assert window.view._image.pixelColor(5, 5) != before
    window.close()
    assert load_edits(path).look.name == "Fuji Velvia 50"


def test_focus_box_follows_rotation(window, tmp_path):
    window.open_photo(tmp_path / "A.NEF")
    settle(window)
    assert window.view._focus == []
    window.focus_toggle.setChecked(True)
    centre = window.view._focus[0].center()
    assert (centre.x(), centre.y()) == pytest.approx((0.75, 0.25))
    window.right_button.click()
    centre = window.view._focus[0].center()
    assert (centre.x(), centre.y()) == pytest.approx((0.75, 0.75))
    window.open_photo(tmp_path / "manual.NEF")
    settle(window)
    assert window.view._focus == [] and not window.focus_note.isHidden()


@pytest.fixture
def small_preview(monkeypatch):
    monkeypatch.setattr(window_module, "PREVIEW_LONG_EDGE", 30)


def test_zooming_in_brings_full_detail(small_preview, window, tmp_path):
    view = window.view
    view.resize(500, 400)
    window.open_photo(tmp_path / "A.NEF")
    settle(window)
    # The 60 px photo is enlarged to fit, so full detail is wanted at once.
    assert view.is_fitted and view._image.width() == 60
    window.exposure._box.setValue(1)
    settle(window)
    assert view._image.width() == 60
    assert view._image.pixelColor(5, 5) == window._preview_image.pixelColor(5, 5)


def test_zoom_controls(window, tmp_path):
    view = window.view
    window.open_photo(tmp_path / "A.NEF")
    settle(window)
    view._full = view._full * 100  # pretend the photo is 6000 x 4000
    fitted = view.zoom
    assert fitted < 0.5
    view.zoom_to(1.0, QPointF(10, 10))
    assert view.zoom == 1 and not view.is_fitted
    spot = QPointF(300, 200)
    before = view._to_photo(spot)
    view.zoom_to(2.0, spot)
    after = view._to_photo(spot)
    assert (after.x(), after.y()) == pytest.approx((before.x(), before.y()), abs=1e-6)
    view._pan(QPointF(1e6, 1e6))  # cannot drag the photo out of view
    corner = view._to_photo(QPointF(0, 0))
    assert (corner.x(), corner.y()) == pytest.approx((0, 0), abs=1e-6)
    window.focus_toggle.setChecked(True)
    window.actual_button.click()
    assert view.zoom == 1
    assert (view._centre.x(), view._centre.y()) == pytest.approx((0.75, 0.25))
    for _ in range(12):
        view.zoom_out()
    assert view.is_fitted and view.zoom == fitted
    for _ in range(12):
        view.zoom_in()
    assert view.zoom == view.MAX_ZOOM


def test_marks_are_only_on_screen(window, tmp_path):
    window.open_photo(tmp_path / "A.NEF")
    settle(window)
    window.exposure._box.setValue(5)  # everything clips
    settle(window)
    assert window.view._image.pixelColor(5, 5).getRgb()[:3] == (255, 255, 255)
    window.marks_toggle.setChecked(True)
    settle(window)
    assert window.view._image.pixelColor(5, 5).getRgb()[:3] == (255, 40, 40)
    window.export_to(tmp_path / "out.jpg")
    settle(window)
    assert Image.open(tmp_path / "out.jpg").getpixel((5, 5)) == (255, 255, 255)
    window.marks_toggle.setChecked(False)
    settle(window)
    assert window.view._image.pixelColor(5, 5).getRgb()[:3] == (255, 255, 255)


def test_filter_can_be_dragged_and_turned(window, tmp_path):
    view, left = window.view, Qt.MouseButton.LeftButton
    window.open_photo(tmp_path / "A.NEF")
    settle(window)
    assert view._filter is None
    window.gnd_stops._box.setValue(2)

    def drag(start, end):
        QTest.mousePress(view, left, pos=start.toPoint())
        QTest.mouseMove(view, end.toPoint())
        QTest.mouseRelease(view, left, pos=end.toPoint())

    start = view._filter_centre()
    drag(start, start - QPointF(0, view._target().height() / 4))
    assert window.edits.gnd.y == pytest.approx(0.25, abs=0.01)
    centre = view._filter_centre()
    drag(centre + QPointF(view.HANDLE, 0), centre + QPointF(80, 80))
    assert window.edits.gnd.angle == pytest.approx(45, abs=1)
    assert window.gnd_angle._box.value() == window.edits.gnd.angle
    window.right_button.click()
    assert window.edits.gnd.angle == pytest.approx(135, abs=1)
    assert window.edits.gnd.x == pytest.approx(0.75, abs=0.01)
    window.gnd_guides.setChecked(False)
    assert view._filter is None and window.edits.gnd.stops == 2
    settle(window)


def test_sharpening_controls_and_export_size(window, tmp_path):
    path = tmp_path / "A.NEF"
    window.open_photo(path)
    settle(window)
    assert not window.sharpen_radius.isEnabled()
    window.export_size.setValue(30)
    window.sharpen_amount._box.setValue(80)
    window.sharpen_radius._box.setValue(1.5)
    settle(window)
    assert window.sharpen_radius.isEnabled() and window.view._full.toTuple() == (30, 20)
    window.export_to(tmp_path / "out.jpg")
    settle(window)
    assert Image.open(tmp_path / "out.jpg").size == (30, 20)
    window.close()
    saved = load_edits(path)
    assert saved.resize.long_edge == 30
    assert (saved.sharpen.amount, saved.sharpen.radius) == (80, 1.5)


def test_matching_a_reference_fills_in_the_settings(window, tmp_path, monkeypatch):
    monkeypatch.setattr(window_module, "load_picture", lambda path: np.zeros((20, 30, 3), np.uint8))
    monkeypatch.setattr(window_module, "suggest", lambda photo, reference: (
        Suggestion(Sharpen(55, 1.6, 20), False, False) if photo.shape == (20, 30, 3) else None))
    window.open_photo(tmp_path / "A.NEF")
    settle(window)
    window.match_reference(tmp_path / "nice.png")
    assert not window.match_button.isEnabled()
    settle(window)
    assert window.edits.sharpen == Sharpen(55, 1.6, 20) and window.edits.resize.long_edge == 30
    assert window.sharpen_amount._box.value() == 55 and window.match_button.isEnabled()
    assert "nice.png" in window.match_note.text() and "30 px" in window.match_note.text()

    def refuse(photo, reference):
        raise MatchError("no edges")

    monkeypatch.setattr(window_module, "suggest", refuse)
    window.match_reference(tmp_path / "flat.png")
    settle(window)
    assert window.match_note.text() == "no edges" and window.edits.sharpen.amount == 55
    window.open_photo(tmp_path / "B.NEF")
    settle(window)
    assert window.match_note.text() == ""


def test_stacking_opens_the_result(window, tmp_path, monkeypatch):
    texts, told = [], []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: told.append(a[-1]))
    monkeypatch.setattr(window, "_show_stack_progress", lambda *a: texts.append(a))

    def fake(paths, progress):
        progress("half way")
        return Result(tmp_path / "A-B.seagull.tif", 2, ("C.NEF",))

    monkeypatch.setattr(window_module, "create_stack", fake)
    window.stack_burst(["A.NEF", "B.NEF", "C.NEF"])
    assert not window.controls.isEnabled() and not window.stack_action.isEnabled()
    settle(window)
    assert window.photo.path.name == "A-B.seagull.tif" and window.stack_action.isEnabled()
    assert "C.NEF" in told[0]


def test_failed_stack_returns_to_the_open_photo(window, tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[-1]))

    def fail(paths, progress):
        raise StackError("not one burst")

    monkeypatch.setattr(window_module, "create_stack", fail)
    window.open_photo(tmp_path / "A.NEF")
    settle(window)
    window.stack_burst(["A.NEF", "B.NEF"])
    settle(window)
    assert warnings == ["not one burst"]
    assert window.photo.path.name == "A.NEF" and window.controls.isEnabled()
    assert not window.view._image.isNull()
