"""
Basic scaffold test to verify package structure and config paths.
"""

from retailiq import __version__
from retailiq.config import DATA_DIR, MODELS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR


def test_package_version():
    assert __version__ == "0.1.0"


def test_config_paths_exist():
    assert DATA_DIR.exists()
    assert RAW_DATA_DIR.exists()
    assert PROCESSED_DATA_DIR.exists()
    assert MODELS_DIR.exists()
