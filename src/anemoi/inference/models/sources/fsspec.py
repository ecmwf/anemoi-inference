# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
from functools import cached_property
from pathlib import Path
from typing import Any

import fsspec
from fsspec.core import split_protocol
from fsspec.registry import get_filesystem_class

from . import ModelSource, model_source_registry

LOG = logging.getLogger(__name__)


def _is_local_filesystem(url: str) -> bool:
    """Whether the (non-chained) URL targets a filesystem that exposes local files directly.

    Parameters
    ----------
    url : str
        The URL or path to inspect.

    Returns
    -------
    bool
        True if the filesystem has ``local_file=True``, in which case no download is needed.
    """
    protocol = split_protocol(url)[0] or "file"
    return bool(getattr(get_filesystem_class(protocol), "local_file", False))


@model_source_registry.register("fsspec")
class FSSpecModelSource(ModelSource):
    """A model source resolved through `fsspec`.

    Local files (``file://`` URLs) are used in place. Any other filesystem (``s3://``,
    ``https://``, ``memory://``, ...) is downloaded to a local cache first, using
    fsspec's ``simplecache::`` chaining, unless the URL already contains a chain (``::``).
    """

    def __init__(self, source: str, **storage_options: Any):
        """Initialise the source.

        Parameters
        ----------
        source : str
            The fsspec URL of the checkpoint, e.g. ``s3://bucket/model.ckpt``.
            May be an explicit chain such as ``filecache::s3://bucket/model.ckpt``.
        **storage_options : Any
            Options passed to `fsspec.open_local`. When the URL is chained, options for each
            protocol are given as a mapping keyed by the protocol name, e.g.
            ``simplecache={"cache_storage": "/path/to/cache"}`` or ``s3={"anon": True}``.
        """
        self._source = source
        self._storage_options = storage_options

    @cached_property
    def path(self) -> Path:
        """Local path of the model, downloaded to the cache if the filesystem is remote."""
        url = self._source
        if "::" not in url and not _is_local_filesystem(url):
            # In a chain, options are keyed by protocol (e.g. ``s3={...}``); flat options
            # would reach the cache layer, not the remote filesystem.
            url = f"simplecache::{url}"
            LOG.info("Downloading %s through the fsspec simplecache", self._source)

        path = fsspec.open_local(url, **self._storage_options)
        if not isinstance(path, str):
            raise ValueError(f"Failed to obtain a single local path from fsspec for {self._source!r}")
        return Path(path)

    def __repr__(self):
        return f"FSSpecModelSource(source={self._source})"
