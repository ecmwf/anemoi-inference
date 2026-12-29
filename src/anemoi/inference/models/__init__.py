# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import os

from anemoi.utils.registry import Registry
from fsspec.core import split_protocol
from fsspec.registry import known_implementations
from fsspec.registry import registry as registered_implementations

from anemoi.inference.model_source import BaseModelSource

from .modifiers import model_modifier_registry
from .sources import model_source_registry

model_registry: Registry[BaseModelSource] = Registry(__name__)


def _merge_registries(*registries):
    target = model_registry
    # force loading of the main registry
    _ = target.factories

    for source in registries:
        for name, factory in source.factories.items():
            try:
                target.register(name, factory, aliases=source.aliases().get(name, None))
            except AssertionError as e:
                raise AssertionError(f"Duplicate filter name: {name} in {source.package} registry") from e


def create_model_source(config: dict | str | os.PathLike, **kwargs) -> BaseModelSource:
    """Create a model source.

    Parameters
    ----------
    config : dict | str | os.PathLike
        The configuration for the model source. A string with a fsspec protocol
        (e.g. ``s3://...`` or ``simplecache::s3://...``) is treated as a fsspec URL,
        any other string or path-like as a local file.
    **kwargs : Any
        Additional keyword arguments to pass to the model source constructor.

    Returns
    -------
    BaseModelSource
        The created model source.

    Raises
    ------
    ValueError
        If a string config uses a protocol unknown to fsspec.
    """
    if isinstance(config, os.PathLike):
        config = os.fspath(config)

    if isinstance(config, str):
        protocol, _ = split_protocol(config)
        if protocol is None:
            config = {"file": config}
        else:
            # chained URLs look like `simplecache::s3://bucket/key`
            # protocols registered at runtime (`fsspec.register_implementation`) count as known too
            unknown = [
                p
                for p in protocol.split("::")
                if p not in known_implementations and p not in registered_implementations
            ]
            if unknown:
                raise ValueError(f"Unknown fsspec protocol {unknown[0]!r} in model source {config!r}")
            config = {"fsspec": config}

    return model_registry.from_config(config, **kwargs)


_merge_registries(model_source_registry, model_modifier_registry)
