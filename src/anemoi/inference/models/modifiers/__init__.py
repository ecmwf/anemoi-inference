# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from copy import deepcopy
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from anemoi.utils.registry import Registry

from anemoi.inference.model_source import BaseModelSource

if TYPE_CHECKING:
    from anemoi.inference.lazy import torch
    from anemoi.inference.metadata import Metadata


class ModifyingModelSource(BaseModelSource):
    """A generic model source that can wrap any specific model source.

    Therefore, can be a modifier with a resolved underlying model source.

    Subclasses customise the wrapped source through two hooks:

    - `modify_metadata`, applied once to a copy of the metadata of the wrapped source,
      which is then served by `load_metadata`.
    - `modify`, applied to the model loaded by the wrapped source, before it is moved to the requested device.
    """

    load_device: "str | None" = None
    """Device on which the wrapped source loads the model before `modify` is applied.
    By default (`None`) the requested device is used."""

    def __init__(self, source: str | dict):
        from anemoi.inference.models import create_model_source

        self._source = create_model_source(source)

    @property
    def source(self) -> "BaseModelSource":
        return self._source

    @property
    def path(self) -> Path:
        """Return the path to the model source."""
        return self.source.path

    def modify_metadata(self, metadata: "Metadata") -> None:
        """Modify the metadata in-place, if needed.

        Parameters
        ----------
        metadata : Metadata
            Copy of the metadata and supporting arrays of the wrapped source.
        """

    def modify(self, model: "torch.nn.Module") -> "torch.nn.Module":
        """Modify the model loaded by the wrapped source, if needed.

        Parameters
        ----------
        model : torch.nn.Module
            The model loaded by the wrapped source, on `load_device`.

        Returns
        -------
        torch.nn.Module
            The modified model.
        """
        return model

    @cached_property
    def _metadata(self) -> "Metadata":
        """The metadata of the wrapped source, modified by `modify_metadata`. Computed once."""
        from anemoi.inference.metadata import Metadata

        metadata, supporting_arrays = self.source.load_metadata(supporting_arrays=True)

        # Never modify what the wrapped source returned, it may be cached.
        # The supporting arrays are only ever replaced by key, so a shallow copy of the mapping suffices.
        modified = Metadata(deepcopy(metadata), dict(supporting_arrays))
        self.modify_metadata(modified)
        return modified

    def load_metadata(self, supporting_arrays: bool = False) -> "tuple[dict, dict]":
        """Load the metadata of the wrapped source, modified by `modify_metadata`."""
        if supporting_arrays:
            return self._metadata._metadata, self._metadata._supporting_arrays
        return self._metadata._metadata  # type: ignore[return-value]

    def load(self, device: "torch.device | str | None" = None) -> "torch.nn.Module":
        """Load the model with the wrapped source, modify it with `modify` and move it to `device`."""
        model = self.source.load(device=self.load_device or device)
        model = self.modify(model)
        return model.to(device)


model_modifier_registry: Registry[ModifyingModelSource] = Registry(__name__)

__all__ = ["model_modifier_registry", "ModifyingModelSource"]
