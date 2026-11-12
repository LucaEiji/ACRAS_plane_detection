from acras import __version__
from acras.paths import DATA_DIR, PROJECT_ROOT


def test_package_metadata() -> None:
    assert __version__ == "0.1.0"


def test_project_paths() -> None:
    assert PROJECT_ROOT.is_dir()
    assert DATA_DIR == PROJECT_ROOT / "data"
