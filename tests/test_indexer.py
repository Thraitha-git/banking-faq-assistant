"""Tests for index building and upload handling."""
import pytest

from src import config
from src.indexer import build_from_folder, save_uploads
from src.vector_store import load_store


def test_builds_a_loadable_index(tmp_path):
    pages, count, warnings = build_from_folder(config.SAMPLE_DIR, tmp_path)
    index, chunks = load_store(tmp_path)
    assert (pages, warnings) == (12, [])
    assert index.ntotal == len(chunks) == count


def test_failed_build_removes_the_old_index(tmp_path):
    target, empty = tmp_path / "index", tmp_path / "empty"
    empty.mkdir()
    build_from_folder(config.SAMPLE_DIR, target)
    with pytest.raises(ValueError):
        build_from_folder(empty, target)
    with pytest.raises(FileNotFoundError):
        load_store(target)


def test_uploads_replace_old_files_and_drop_paths(tmp_path):
    folder = tmp_path / "uploads"
    save_uploads([("old.pdf", b"1")], folder)
    save_uploads([("../../new.pdf", b"2")], folder)
    assert [p.name for p in folder.iterdir()] == ["new.pdf"]