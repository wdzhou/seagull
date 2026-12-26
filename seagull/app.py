"""Entry point: `seagull [photo]`."""

import sys

from PySide6.QtGui import QColorSpace, QSurfaceFormat
from PySide6.QtWidgets import QApplication

from .ui.window import MainWindow


def main() -> int:
    # Tell macOS our pixels are sRGB, so colours are right on wide-gamut displays.
    surface = QSurfaceFormat.defaultFormat()
    surface.setColorSpace(QColorSpace(QColorSpace.NamedColorSpace.SRgb))
    QSurfaceFormat.setDefaultFormat(surface)

    app = QApplication(sys.argv)
    app.setApplicationName("Seagull")
    app.setOrganizationName("Seagull")
    window = MainWindow()
    window.show()
    if len(sys.argv) > 1:
        window.open_photo(sys.argv[1])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
