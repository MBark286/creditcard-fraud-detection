from src.core import config
from src.core.logging import setup_ml_logging


def test_setup_ml_logging_survives_unwritable_artifacts_dir(monkeypatch, tmp_path):
    """
    Regression test: setup_ml_logging() used to open the training-log file
    sink with no error handling, so importing src.core anywhere (every API
    module, every test) would crash the whole process if ARTIFACTS_DIR
    wasn't writable (e.g. a read-only container). File logging must
    degrade gracefully instead of taking down the app.
    """
    not_a_directory = tmp_path / "blocked"
    not_a_directory.write_text("a file, not a directory")
    monkeypatch.setattr(config.settings, "ARTIFACTS_DIR", not_a_directory)

    setup_ml_logging()  # must not raise, even though training.log can't be created
