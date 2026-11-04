"""Keep GUI tests offscreen and all runtime files away from personal settings."""
import atexit
import copy
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
_runtime = tempfile.TemporaryDirectory(prefix='.yolotoolbox-tests-', dir=ROOT)
RUNTIME_DIR = Path(_runtime.name)
atexit.register(_runtime.cleanup)
for name in ('ultralytics', 'matplotlib'):
    (RUNTIME_DIR / name).mkdir()
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['YOLO_CONFIG_DIR'] = str(RUNTIME_DIR / 'ultralytics')
os.environ['MPLCONFIGDIR'] = str(RUNTIME_DIR / 'matplotlib')
os.environ['YOLO_AUTOINSTALL'] = 'False'

_app = None


def get_app():
    """Return one QApplication, kept alive for the entire test process."""
    global _app
    from PyQt6.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication([])
    _app.setQuitOnLastWindowClosed(False)
    return _app


def temporary_directory():
    return tempfile.TemporaryDirectory(dir=RUNTIME_DIR)


@contextmanager
def isolated_settings(values=None):
    """Yield a scratch directory with an isolated settings cache and JSON file."""
    from core import settings
    with temporary_directory() as directory:
        root = Path(directory)
        config = root / 'config'
        with patch.multiple(settings, CONFIG_DIR=config,
                            CONFIG_FILE=config / 'user_settings.json',
                            _FALLBACK_FILE=root / 'fallback' / 'user_settings.json',
                            _cache=copy.deepcopy(values or {})):
            yield root
