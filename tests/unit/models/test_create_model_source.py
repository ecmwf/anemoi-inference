# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from pathlib import Path

import pytest

from anemoi.inference.models import create_model_source
from anemoi.inference.models.sources.file import FileModelSource
from anemoi.inference.models.sources.fsspec import FSSpecModelSource


def test_create_model_source_from_path(tmp_path: Path) -> None:
    """A ``Path`` is treated like a string path and selects the file source."""
    ckpt = tmp_path / "model.ckpt"
    ckpt.write_bytes(b"fake checkpoint bytes")

    source = create_model_source(ckpt)

    assert isinstance(source, FileModelSource)
    assert source.path == ckpt


@pytest.mark.parametrize(
    "config, expected",
    [
        ("model.ckpt", FileModelSource),
        ("/abs/dir/model.ckpt", FileModelSource),
        ("C:\\models\\model.ckpt", FileModelSource),
        ("C:/models/model.ckpt", FileModelSource),
        (Path("dir/model.ckpt"), FileModelSource),
        ("file:///abs/dir/model.ckpt", FSSpecModelSource),
        ("s3://bucket/model.ckpt", FSSpecModelSource),
        ("simplecache::s3://bucket/model.ckpt", FSSpecModelSource),
    ],
)
def test_create_model_source_dispatch_on_protocol(config: str | Path, expected: type) -> None:
    """Strings with an fsspec protocol (possibly chained) use fsspec, plain paths use the file source."""
    assert type(create_model_source(config)) is expected


@pytest.mark.parametrize(
    "config, protocol",
    [
        ("nonsense://bucket/model.ckpt", "nonsense"),
        ("simplecache::nonsense://bucket/model.ckpt", "nonsense"),
    ],
)
def test_create_model_source_unknown_protocol(config: str, protocol: str) -> None:
    """A protocol unknown to fsspec is reported by name."""
    with pytest.raises(ValueError, match=f"Unknown fsspec protocol '{protocol}'"):
        create_model_source(config)
