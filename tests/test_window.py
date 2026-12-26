"""Drives the real window offscreen, with the raw decoder replaced by a stub."""

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QSettings, QThread
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from seagull.core.edits import Edits
from seagull.core.metadata import Metadata
from seagull.core.raw import Photo, RawError
from seagull.core.sidecar import load_edits, save_edits, sidecar_path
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
        return Photo(path, np.full((40, 60, 3), 0.1, np.float32), Metadata())

    monkeypatch.setattr(window_module, "load_raw", fake_load)
    win = window_module.MainWindow()
    yield win
    win.close()


def settle(win):
    deadline = time.monotonic() + 5
    while win._jobs or win._rendering:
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
        lambda image: (threads.append(QThread.currentThread()), show(image)),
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
