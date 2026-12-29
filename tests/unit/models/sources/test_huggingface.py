# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

from anemoi.inference.checkpoint import Checkpoint


@pytest.fixture(scope="session")
def fake_huggingface_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a fake huggingface repo download.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Factory for temporary directories.

    Returns
    -------
    Path
        Path to the fake huggingface repo.
    """
    tmp_dir = tmp_path_factory.mktemp("repo")
    fn = tmp_dir / "model.ckpt"
    fn.write_text("TESTING", encoding="utf-8")
    return tmp_dir


@pytest.fixture(scope="session")
def fake_huggingface_ckpt(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a fake huggingface ckpt download.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Factory for temporary directories.

    Returns
    -------
    pathlib.Path
        Path to the fake huggingface checkpoint.
    """
    tmp_dir = tmp_path_factory.mktemp("repo")
    fn = tmp_dir / "model.ckpt"
    fn.write_text("TESTING", encoding="utf-8")
    return fn


@patch("anemoi.inference.models.sources.huggingface.snapshot_download")
@pytest.mark.parametrize("ckpt", ["organisation/test_repo"])
def test_huggingface_repo_download_str(
    huggingface_mock: unittest.mock.Mock,
    monkeypatch: pytest.MonkeyPatch,
    ckpt: str,
    fake_huggingface_repo: Path,
) -> None:
    """Test downloading a huggingface repo using a string identifier.

    Parameters
    ----------
    huggingface_mock : unittest.mock.Mock
        Mock for the huggingface snapshot download.
    monkeypatch : pytest.MonkeyPatch
        Monkeypatch fixture for modifying attributes.
    ckpt : str
        Checkpoint identifier.
    fake_huggingface_repo : pathlib.Path
        Path to the fake huggingface repo.
    """
    huggingface_mock.return_value = fake_huggingface_repo
    checkpoint = Checkpoint({"huggingface": ckpt})
    assert checkpoint.path == fake_huggingface_repo / "model.ckpt"

    assert huggingface_mock.called
    huggingface_mock.assert_called_once_with(repo_id=ckpt)


@patch("anemoi.inference.models.sources.huggingface.snapshot_download")
@pytest.mark.parametrize("ckpt", [{"repo": "organisation/test_repo"}])
def test_huggingface_repo_download_dict(
    huggingface_mock: unittest.mock.Mock,
    monkeypatch: pytest.MonkeyPatch,
    ckpt: dict[str, str],
    fake_huggingface_repo: Path,
) -> None:
    """Test downloading a huggingface repo using a dictionary identifier.

    Parameters
    ----------
    huggingface_mock : unittest.mock.Mock
        Mock for the huggingface snapshot download.
    monkeypatch : pytest.MonkeyPatch
        Monkeypatch fixture for modifying attributes.
    ckpt : Dict[str, str]
        Checkpoint identifier.
    fake_huggingface_repo : pathlib.Path
        Path to the fake huggingface repo.
    """
    huggingface_mock.return_value = fake_huggingface_repo

    checkpoint = Checkpoint({"huggingface": ckpt})
    assert checkpoint.path == fake_huggingface_repo / "model.ckpt"

    assert huggingface_mock.called
    huggingface_mock.assert_called_once_with(repo_id="organisation/test_repo")


@patch("anemoi.inference.models.sources.huggingface.hf_hub_download")
@pytest.mark.parametrize("ckpt", [{"repo": "organisation/test_repo", "filename": "model.ckpt"}])
def test_huggingface_file_download(
    huggingface_mock: unittest.mock.Mock,
    monkeypatch: pytest.MonkeyPatch,
    ckpt: dict[str, str],
    fake_huggingface_ckpt: Path,
) -> None:
    """Test downloading a specific file from a huggingface repo.

    Parameters
    ----------
    huggingface_mock : unittest.mock.Mock
        Mock for the huggingface file download.
    monkeypatch : pytest.MonkeyPatch
        Monkeypatch fixture for modifying attributes.
    ckpt : Dict[str, str]
        Checkpoint identifier.
    fake_huggingface_ckpt : pathlib.Path
        Path to the fake huggingface checkpoint.
    """
    huggingface_mock.return_value = fake_huggingface_ckpt

    checkpoint = Checkpoint({"huggingface": ckpt})
    assert checkpoint.path == fake_huggingface_ckpt

    assert huggingface_mock.called
    huggingface_mock.assert_called_once_with(repo_id="organisation/test_repo", filename="model.ckpt")


@patch("anemoi.inference.models.sources.huggingface.snapshot_download")
def test_huggingface_extra_options_snapshot(huggingface_mock: unittest.mock.Mock, fake_huggingface_repo: Path) -> None:
    """Extra options such as ``revision`` reach `snapshot_download`."""
    huggingface_mock.return_value = fake_huggingface_repo

    checkpoint = Checkpoint(
        {"huggingface": {"repo": "organisation/test_repo", "revision": "v1", "local_files_only": True}}
    )
    assert checkpoint.path == fake_huggingface_repo / "model.ckpt"

    huggingface_mock.assert_called_once_with(repo_id="organisation/test_repo", revision="v1", local_files_only=True)


@patch("anemoi.inference.models.sources.huggingface.hf_hub_download")
def test_huggingface_extra_options_file(huggingface_mock: unittest.mock.Mock, fake_huggingface_ckpt: Path) -> None:
    """Extra options such as ``revision`` reach `hf_hub_download`."""
    huggingface_mock.return_value = fake_huggingface_ckpt

    checkpoint = Checkpoint(
        {
            "huggingface": {
                "repo": "organisation/test_repo",
                "filename": "model.ckpt",
                "revision": "abc123",
                "cache_dir": "/tmp/cache",
            }
        }
    )
    assert checkpoint.path == fake_huggingface_ckpt

    huggingface_mock.assert_called_once_with(
        repo_id="organisation/test_repo", filename="model.ckpt", revision="abc123", cache_dir="/tmp/cache"
    )


@patch("anemoi.inference.models.sources.huggingface.snapshot_download")
def test_huggingface_download_once(huggingface_mock: unittest.mock.Mock, fake_huggingface_repo: Path) -> None:
    """The download is resolved once per source, however often the path is read."""
    huggingface_mock.return_value = fake_huggingface_repo

    checkpoint = Checkpoint({"huggingface": "organisation/test_repo"})
    for _ in range(3):
        assert checkpoint.path == fake_huggingface_repo / "model.ckpt"

    huggingface_mock.assert_called_once()


@pytest.mark.parametrize("config", [{}, {"repo_id": "organisation/test_repo"}])
def test_huggingface_repo_arguments_error(config: dict[str, str]) -> None:
    """A missing ``repo``, or the unsupported ``repo_id``, is an error."""
    with pytest.raises(TypeError, match="repo"):
        Checkpoint({"huggingface": config})


@patch("anemoi.inference.models.sources.huggingface.hf_hub_download")
@patch("anemoi.inference.models.sources.huggingface.snapshot_download")
@pytest.mark.parametrize("extra", [{}, {"filename": "model.ckpt"}])
def test_huggingface_repo_and_repo_id_error(
    snapshot_mock: unittest.mock.Mock, file_mock: unittest.mock.Mock, extra: dict[str, str]
) -> None:
    """Giving ``repo_id`` together with ``repo`` is rejected, not silently overridden."""
    config = {"repo": "organisation/expected", "repo_id": "organisation/unexpected", **extra}

    with pytest.raises(TypeError, match="use `repo`"):
        Checkpoint({"huggingface": config})

    snapshot_mock.assert_not_called()
    file_mock.assert_not_called()


@patch("anemoi.inference.models.sources.huggingface.snapshot_download")
def test_huggingface_ambiguous_repo(huggingface_mock: unittest.mock.Mock, tmp_path: Path) -> None:
    """A repository without exactly one ckpt file asks for a ``filename``."""
    (tmp_path / "a.ckpt").write_text("A", encoding="utf-8")
    (tmp_path / "b.ckpt").write_text("B", encoding="utf-8")
    huggingface_mock.return_value = tmp_path

    checkpoint = Checkpoint({"huggingface": "organisation/test_repo"})
    with pytest.raises(ValueError, match="filename"):
        _ = checkpoint.path
