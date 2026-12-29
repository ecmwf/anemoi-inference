# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from abc import abstractmethod
from pathlib import Path
from typing import Self

from anemoi.utils.registry import Registry

from anemoi.inference.model_source import BaseModelSource


class ModelSource(BaseModelSource):
    """A resolved model source, representing a model that has a concrete path."""

    @property
    def source(self) -> Self:
        return self

    @property
    @abstractmethod
    def path(self) -> Path:
        """Return the path to the resolved model source."""
        raise NotImplementedError("As a resolved model source, the path must be implemented.")


model_source_registry: Registry[ModelSource] = Registry(__name__)

__all__ = ["model_source_registry", "ModelSource"]
