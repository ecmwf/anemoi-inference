# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from pathlib import Path
from unittest.mock import patch

import fsspec
import pytest

from anemoi.inference.models import create_model_source
from anemoi.inference.models.sources.file import FileModelSource
from anemoi.inference.models.sources.fsspec import FSSpecModelSource

PAYLOAD = b"fake checkpoint bytes"


@pytest.fixture
def memory_checkpoint():
    """Put a fake checkpoint in fsspec's in-memory filesystem."""
    fs = fsspec.filesystem("memory")
    fs.pipe("/some/model.ckpt", PAYLOAD)
    yield "memory://some/model.ckpt"
    fs.rm("/some/model.ckpt")


def test_fsspec_remote_is_cached_locally(memory_checkpoint: str, tmp_path: Path) -> None:
    """A non-local filesystem is downloaded to the cache storage."""
    cache = tmp_path / "cache"
    source = FSSpecModelSource(memory_checkpoint, simplecache={"cache_storage": str(cache)})

    path = source.path

    assert isinstance(path, Path)
    assert path.is_file()
    assert path.read_bytes() == PAYLOAD
    assert cache in path.parents


def test_fsspec_explicit_chain_is_respected(memory_checkpoint: str, tmp_path: Path) -> None:
    """A URL which already has a caching chain is not wrapped again."""
    cache = tmp_path / "cache"
    source = FSSpecModelSource(f"simplecache::{memory_checkpoint}", simplecache={"cache_storage": str(cache)})

    assert source.path.read_bytes() == PAYLOAD
    assert cache in source.path.parents


def test_fsspec_local_file_url_is_not_copied(tmp_path: Path) -> None:
    """A local ``file://`` URL resolves to the original file."""
    ckpt = tmp_path / "model.ckpt"
    ckpt.write_bytes(PAYLOAD)

    source = FSSpecModelSource(f"file://{ckpt}")

    assert source.path == ckpt


def test_fsspec_path_resolved_once(memory_checkpoint: str, tmp_path: Path) -> None:
    """The path is resolved (and downloaded) once per source instance."""
    source = FSSpecModelSource(memory_checkpoint, simplecache={"cache_storage": str(tmp_path / "cache")})

    with patch("anemoi.inference.models.sources.fsspec.fsspec.open_local", wraps=fsspec.open_local) as open_local:
        first = source.path
        second = source.path

    assert first == second
    open_local.assert_called_once()


def test_create_model_source_dispatch(memory_checkpoint: str, tmp_path: Path) -> None:
    """Plain strings and mappings select the expected source."""
    ckpt = tmp_path / "model.ckpt"
    ckpt.write_bytes(PAYLOAD)

    assert isinstance(create_model_source(str(ckpt)), FileModelSource)
    assert isinstance(create_model_source({"file": str(ckpt)}), FileModelSource)
    assert isinstance(create_model_source({"file": {"path": str(ckpt)}}), FileModelSource)
    assert isinstance(create_model_source(memory_checkpoint), FSSpecModelSource)
    assert isinstance(create_model_source({"fsspec": memory_checkpoint}), FSSpecModelSource)
    assert isinstance(create_model_source({"fsspec": {"source": memory_checkpoint}}), FSSpecModelSource)


def test_removed_aliases_are_not_registered() -> None:
    """The ``fs`` and ``path`` aliases are not registered."""
    from anemoi.inference.models import model_registry

    aliases = {alias for names in model_registry.aliases().values() for alias in names}
    assert "fs" not in aliases
    assert "path" not in aliases


def test_file_source_missing(tmp_path: Path) -> None:
    """A missing file is reported."""
    with pytest.raises(FileNotFoundError, match="does not exist"):
        _ = create_model_source(str(tmp_path / "missing.ckpt")).path
