# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import glob
import logging
import os
import warnings
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime
from functools import cached_property
from typing import Any

import numpy as np
from anemoi.transform import Field
from anemoi.transform import FieldList
from anemoi.transform.fields import metadata_key
from anemoi.transform.variables import Variable
from earthkit.data.utils.dates import to_datetime
from numpy.typing import DTypeLike

from anemoi.inference.context import Context
from anemoi.inference.decorators import format_dataset_name
from anemoi.inference.decorators import main_argument
from anemoi.inference.fields import name_fields
from anemoi.inference.metadata import Metadata
from anemoi.inference.types import Date
from anemoi.inference.types import FloatArray
from anemoi.inference.types import State

from ..checks import check_data
from ..input import Input

LOG = logging.getLogger(__name__)


# The legacy keys exposed to namer callables (rule matching in RulesNamer,
# user-supplied namers), with their component paths derived from the single
# mapping in anemoi.transform.fields. The namer interface is a sanctioned
# legacy surface, so the deprecation warning is silenced while deriving.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    _NAMER_KEYS = {
        key: metadata_key(key)
        for key in ("param", "levelist", "levtype", "valid_datetime", "base_datetime", "step", "number")
    }


def _get_metadata_dict(field: Any) -> dict[str, Any]:
    """Build a metadata dictionary from a field for use with namer functions.

    Reads the raw GRIB keys first — namer rules are written against the
    GRIB vocabulary (e.g. ``levtype: sfc``), which the component vocabulary
    does not preserve — then falls back to the component paths derived from
    :func:`anemoi.transform.fields.metadata_key` for fields not backed by
    GRIB.

    Parameters
    ----------
    field : Any
        The field to extract metadata from.

    Returns
    -------
    dict
        A dictionary of legacy metadata key-value pairs.
    """
    result = {}

    for key in ("param", "levelist", "levtype", "shortName", "dataDate", "dataTime"):
        try:
            result[key] = field.metadata(key)
        except (KeyError, TypeError, AttributeError):
            pass

    for key, path in _NAMER_KEYS.items():
        if key not in result:
            value = field.get(path, default=None)
            if value is not None:
                result[key] = value

    return result


def _name_fields(data: Any, namer: callable) -> Any:
    """Apply a namer function to all fields and set labels.name.

    Fields that already carry an explicit ``labels.name`` (for example,
    fields synthesised by a transform filter via
    :meth:`anemoi.transform.Field.with_name`) are left untouched: the namer
    derives legacy (GRIB-vocabulary) keys such as ``levtype``, which fall
    back to the component vocabulary for a field whose raw metadata is no
    longer accessible after a filter overrides one of its components, and
    that fallback is not guaranteed to match the vocabulary the namer
    expects (e.g. ``mean_sea`` instead of ``sfc``), so re-deriving the name
    can silently produce the wrong one.

    Parameters
    ----------
    data : Any
        The fieldlist to name.
    namer : callable
        The namer function: (field, metadata_dict) -> str.

    Returns
    -------
    Any
        A new fieldlist with labels.name set on each field.
    """
    named = []
    for f in data:
        if f.get("labels.name", default=None) is not None:
            named.append(f)
            continue
        md = _get_metadata_dict(f)
        name = namer(f, md)
        named.append(f.set(**{"labels.name": name}))
    return FieldList.from_fields(named)


def find_variable(data: FieldList, name: str, namer: callable, **kwargs: Any) -> FieldList:
    """Find a variable in an earthkit FieldList.

    Parameters
    ----------
    data : FieldList
        The data to search.
    name : str
        The name of the variable to find.
    namer: callable
        The namer function to use for naming fields.
    **kwargs : Any
        Additional arguments for selecting the variable.

    Returns
    -------
    FieldList
        The selected variable (FieldList subset).
    """
    data = name_fields(data, namer)
    return data.sel(**{"labels.name": name}, **kwargs)


class RulesNamer:
    """A namer that uses rules to generate names."""

    def __init__(self, rules: Any, default_namer: Callable[[Any, dict[str, Any]], str]) -> None:
        """Initialize the RulesNamer.

        Parameters
        ----------
        rules : List[List[Dict[str, Any], Dict[str, Any]]]
            The rules for naming.
        default_namer : Callable[[Any, Dict[str, Any]], str]
            The default namer to use if no rules match.
        """
        self.rules = rules
        self.default_namer = default_namer
        # Rendered names come from the shared anemoi.transform.naming factory
        # (one Naming per distinct template, built lazily), so a rule template
        # such as "t_{level}" names fields with exactly the same semantics as
        # anemoi-datasets used when the training dataset was built.
        self._naming_cache: dict[str, Any] = {}

    def __call__(self, field: Field, original_metadata: dict[str, Any]) -> str:
        """Generate a name for the field.

        Parameters
        ----------
        field : Field
            The field for which to generate a name.
        original_metadata : Dict[str, Any]
            The original metadata of the field.

        Returns
        -------
        str
            The generated name.
        """
        for rule in self.rules:
            assert len(rule) == 2, rule
            ok = True
            for k, v in rule[0].items():
                if original_metadata.get(k) != v:
                    ok = False
            if ok:
                return self.substitute(rule[1], field, original_metadata)

        return self.default_namer(field, original_metadata)

    def substitute(self, template: str, field: Field, original_metadata: dict[str, Any]) -> str:
        """Render a rule's name template through the transform naming factory.

        The template is turned into a :class:`~anemoi.transform.naming.Naming`
        via :func:`~anemoi.transform.naming.create_naming` and evaluated
        against the field. This reuses the datasets-side factory, so legacy
        bare keys (``{param}``, ``{level}``) are translated to earthkit-data
        1.0 component paths, missing values drop their separator, and surface
        ``_0`` suffixes are stripped — matching training-time names.

        Parameters
        ----------
        template : str
            The name template (e.g. ``"t_{level}"``).
        field : Field
            The field for which to generate a name.
        original_metadata : Dict[str, Any]
            The original metadata of the field (unused; kept for signature
            compatibility with the legacy substitution).

        Returns
        -------
        str
            The generated name.
        """
        naming = self._naming_cache.get(template)
        if naming is None:
            from anemoi.transform.naming import create_naming

            naming = create_naming(template)
            self._naming_cache[template] = naming
        return naming.name(field)


class EkdInput(Input):
    """Handles earthkit-data FieldList as input."""

    def __init__(
        self,
        context: Context,
        metadata: Metadata,
        *,
        namer: Any | None = None,
        **kwargs,
    ) -> None:
        """Initialize the EkdInput.

        Parameters
        ----------
        context : Any
            The context in which the input is used.
        metadata : Metadata
            Metadata corresponding to the dataset this input is handling.
        namer : callable or dict or str, optional
            Optional namer for the input. A ``dict`` of the form
            ``{"rules": [...]}`` builds a :class:`RulesNamer`; a ``str`` (a
            registered naming scheme or a ``{key}`` template) is built with
            :func:`anemoi.transform.naming.create_naming`; a callable is used
            as-is with the ``(field, metadata) -> str`` signature. Defaults to
            the checkpoint's own scheme via :meth:`Metadata.default_namer`.
        """
        super().__init__(context, metadata, **kwargs)

        if isinstance(namer, dict):
            assert "rules" in namer, namer
            assert len(namer) == 1, namer
            namer = RulesNamer(namer["rules"], self.metadata.default_namer())
        elif isinstance(namer, str):
            # A string namer (a registered scheme name such as "param" or a
            # template such as "{param}_{levelist}") is built with the shared
            # anemoi.transform.naming factory — the same factory anemoi-datasets
            # uses at dataset-build time — and adapted to the (field, metadata)
            # namer callable interface.
            from anemoi.transform.naming import create_naming

            naming = create_naming(namer)
            namer = lambda field, metadata: naming.name(field)  # noqa: E731

        self._namer = namer if namer is not None else self.metadata.default_namer()
        assert callable(self._namer), type(self._namer)

    def _filter_and_sort(
        self,
        data: FieldList,
        *,
        dates: list[Date],
        title: str,
        select_reference_date: bool = False,
        **kwargs,
    ) -> FieldList:
        """Filter and sort the earthkit FieldList.

        Parameters
        ----------
        data : FieldList
            The data to filter and sort.
        dates : List[Date]
            The list of dates to select.
        title : str
            The title for logging.
        select_reference_date: bool, optional
            Also include the reference date when selecting data from the FieldList.
            If False (default), only the valid date is considered.
        **kwargs : Any
            Additional arguments for selecting the variable.

        Returns
        -------
        FieldList
            The filtered and sorted data.
        """

        data = name_fields(data, self._namer)

        with Timer("") as timer:
            subset_data = data.sel(**{"labels.name": self.variables}).order_by(
                **{"labels.name": self.variables, "time.valid_datetime": "ascending"}
            )
            timer.title = (
                f"Selecting {len(subset_data)}/{len(data)} fields by {dict_to_human({'name': self.variables})}"
            )
        return subset_data

    def _find_variable(self, data: FieldList, name: str, **kwargs: Any) -> FieldList:
        """Find a variable in the earthkit FieldList selection.

        Parameters
        ----------
        data : FieldList
            The data to search.
        name : str
            The name of the variable to find.
        **kwargs : Any
            Additional arguments for selecting the variable.

        Returns
        -------
        FieldList
            The selected variable (FieldList subset).
        """

        return find_variable(data, name, self._namer, **kwargs)

    def _create_state(
        self,
        fields: FieldList,
        *,
        dates: list[Date],
        latitudes: FloatArray | None = None,
        longitudes: FloatArray | None = None,
        dtype: DTypeLike = np.float32,
        flatten: bool = True,
        ref_date_index: int = -1,
        **kwargs,
    ) -> State:
        """Create a state from an FieldList.

        Notes
        -----
        - The `fields` argument must be an earthkit FieldList.
        - This method intentionally converts state["fields"] from a FieldList to
          a Dict[str, np.ndarray] with shape (len(dates), n_points).
        - Pre-processors are run while state["fields"] is still a FieldList.

        Parameters
        ----------
        fields : FieldList
            The ekd fields.
        dates : List[Date]
            The dates for which to create the input state.
        latitudes : Optional[FloatArray]
            The latitudes.
        longitudes : Optional[FloatArray]
            The longitudes.
        dtype : DTypeLike
            The data type.
        flatten : bool
            Whether to flatten the data.
        ref_date_index: int = -1
            The index in `dates` to use as reference date for the state.
        **kwargs : Any
            Additional arguments for selecting the variable.

        Returns
        -------
        State
            The created input state with state["fields"] as Dict[str, np.ndarray].
        """
        if latitudes is None and longitudes is None:
            try:
                latitudes, longitudes = fields[0].geography.latlons(flatten=True)
                LOG.info(
                    "%s: using `latitudes` and `longitudes` from the first input field",
                    self.__class__.__name__,
                )
            except Exception as e:
                LOG.info(
                    "%s: could not get `latitudes` and `longitudes` from the input fields.\n%s",
                    self.__class__.__name__,
                    e,
                )
                latitudes = self.metadata.latitudes
                longitudes = self.metadata.longitudes
                if latitudes is not None and longitudes is not None:
                    LOG.info(
                        "%s: using `latitudes` and `longitudes` found in the checkpoint.",
                        self.__class__.__name__,
                    )
                else:
                    LOG.error(
                        "%s: could not find `latitudes` and `longitudes` in the input fields or the checkpoint.",
                        self.__class__.__name__,
                    )
                    raise e

        state = dict(date=dates[ref_date_index], latitudes=latitudes, longitudes=longitudes, fields=fields)

        dates = sorted([to_datetime(d) for d in dates])
        state["fields"] = self._filter_by_time(
            state["fields"], dates=dates, select_reference_date=kwargs.get("select_reference_date", False)
        )

        # allow hooks to operate on the FieldList before conversion to numpy, but after subsetting by time
        state = self.pre_process(state)

        state_fields = {}

        if len(state["fields"]) == 0:
            raise ValueError("No input fields provided")

        dates = sorted([to_datetime(d) for d in dates])
        date_to_index = {d.isoformat(): i for i, d in enumerate(dates)}

        date_to_index = {d.isoformat(): i for i, d in enumerate(dates)}

        check = defaultdict(set)
        state_variables = {}

        n_points = fields[0].to_numpy(dtype=dtype, flatten=flatten).size
        for field in fields:
            name, valid_datetime = field.name, field.valid_datetime
            if name not in state_fields:
                state_fields[name] = np.full(
                    shape=(len(dates), n_points),
                    fill_value=np.nan,
                    dtype=dtype,
                )

            date_idx = date_to_index[to_datetime(valid_datetime).isoformat()]

            try:
                state_fields[name][date_idx] = field.to_numpy(dtype=dtype, flatten=flatten)
            except ValueError:
                LOG.error(
                    "Error with field %s: expected shape=%s, got shape=%s", name, state_fields[name].shape, field.shape
                )
                LOG.error("dates %s", dates)
                LOG.error("number_of_grid_points %s", self.metadata.number_of_grid_points)
                raise

            state_variables[name] = Variable.from_field(name, field)

            if date_idx in check[name]:
                LOG.error("Duplicate dates for %s: %s", name, date_idx)
                LOG.error("Expected %s", list(date_to_index.keys()))
                LOG.error("Got %s", list(check[name]))
                raise ValueError(f"Duplicate dates for {name}")

            check[name].add(date_idx)

        state["fields"] = state_fields

        for name, idx in check.items():
            if len(idx) != len(dates):
                LOG.error("Missing dates for %s: %s", name, idx)
                LOG.error("Expected %s", list(date_to_index.keys()))
                LOG.error("Got %s", list(idx))
                raise ValueError(f"Missing dates for {name}")

        if trace := self.context.tensor_handlers[self.dataset_name].trace:
            for name in check.keys():
                trace.from_input(name, self)

        # This is our chance to communicate output object
        # This is useful for GRIB that requires a template field
        # to be used as output
        self.set_private_attributes(state, fields)

        state["_input"] = self
        state["_variables"] = state_variables

        return state

    def _create_input_state(
        self,
        input_fields: FieldList,
        *,
        dates: list[Date],
        variables: list[str] | None = None,
        latitudes: FloatArray | None = None,
        longitudes: FloatArray | None = None,
        dtype: DTypeLike = np.float32,
        flatten: bool = True,
        ref_date_index: int = -1,
        **kwargs,
    ) -> State:
        """Create the input state.

        Parameters
        ----------
        input_fields : FieldList
            The input fields.
        dates : list[Date]
            The dates for which to create the input state.
        variables : Optional[List[str]]
            List of variables.
        latitudes : Optional[FloatArray]
            The latitudes.
        longitudes : Optional[FloatArray]
            The longitudes.
        dtype : DTypeLike
            The data type.
        flatten : bool
            Whether to flatten the data.
        ref_date_index : int = -1
            The index in `dates` to use as reference date for the state.
        **kwargs : Any
            Additional arguments for selecting the variable.
        Returns
        -------
        State
            The created input state.
        """

        return self._create_state(
            input_fields,
            dates=dates,
            latitudes=latitudes,
            longitudes=longitudes,
            dtype=dtype,
            flatten=flatten,
            ref_date_index=ref_date_index,
            **kwargs,
        )

    def _load_forcings_state(self, fields: FieldList, *, dates: list[Date], current_state: State) -> State:
        """Load the forcings state.

        Parameters
        ----------
        fields : FieldList
            The fields to load.
        dates : List[Any]
            The list of dates to load.
        current_state : Dict[str, Any]
            The current state.

        Returns
        -------
        State
            The loaded forcings state.
        """
        return self._create_state(
            fields,
            dates=dates,
            latitudes=current_state.get("latitudes", None),
            longitudes=current_state.get("longitudes", None),
            dtype=np.float32,
            flatten=True,
        )

    def set_private_attributes(self, state: State, fields: FieldList) -> None:  # type: ignore
        """Set private attributes to the state.

        Provides geography information if available retrieved from the fields.

        Only the information that the checkpoint metadata cannot already provide is
        reported here, so that a single, always-available earthkit-data accessor backs
        each key. In particular the grid is only described for unstructured grids: any
        grid that can be named in MARS terms is taken from the checkpoint metadata
        downstream (see `TemplateManager.load_template`).
        """
        geography_information = {}

        def get_geography_info(key: str) -> Any | None:
            try:
                combo = list(getattr(f.geography, key, lambda: None)() for f in fields)
            except (NotImplementedError, AttributeError, ValueError):
                # earthkit-data raises NotImplementedError for some keys, and cannot build the
                # geography at all of an unstructured GRIB grid it does not know (e.g. ICON
                # fields without a gridSpec)
                return None
            if len(set(map(str, combo))) == 1 and combo[0] != "None":
                return combo[0]
            return None

        grid_type = get_geography_info("grid_type")
        if grid_type is None:
            # When the geography cannot be built, the raw GRIB key still names the grid type
            grid_types = {f.get("metadata.gridType", default=None) for f in fields}
            grid_type = grid_types.pop() if len(grid_types) == 1 else None

        if grid_type == UNSTRUCTURED_GRID_TYPE:
            # earthkit-data 0.x reported `mars_grid == "undefined"` for these. The grid
            # cannot be named in MARS terms, so describe it by its points instead, and do
            # not advertise an area (it would be meaningless).
            geography_information["grid"] = {
                "latitudes": list(state["latitudes"]),
                "longitudes": list(state["longitudes"]),
            }
        elif area := get_geography_info("area"):
            # `area()` returns a tuple; the rest of the code expects a MARS-style list.
            geography_information["area"] = list(area)

        if geography_information:
            state["_geography"] = geography_information


@main_argument("path")
@format_dataset_name("path")
class FieldlistInput(EkdInput):
    """Handles earthkit-data FieldList as input."""

    patterns: tuple[str, ...]

    def __init__(
        self,
        context: Context,
        metadata: Metadata,
        *,
        path: str,
        **kwargs: Any,
    ) -> None:
        """Initialise the FieldlistInput.

        Parameters
        ----------
        context : Any
            The context in which the input is used.
        path : str
            Path, directory or glob pattern to file(s). Examples:
              - "/path/to/file.grib"
              - "/path/to/*.grib"
              - "/path/to/**/*.grib2"
              - "/path/to/directory/"
        **kwargs : Any
            Additional keyword arguments.
        """
        super().__init__(context, metadata, **kwargs)
        self.path = path

    def create_input_state(self, *, dates: list[Date], ref_date_index: int = -1, **kwargs) -> State:
        """Create the input state for the given date.

        Parameters
        ----------
        dates : list[Date]
            The dates for which to create the input state.
        ref_date_index : int = -1
            The index in `dates` to use as reference date for the state.
        **kwargs : Any
            Additional keyword arguments.

        Returns
        -------
        State
            The created input state.
        """
        return self._create_input_state(self._fieldlist, dates=dates, ref_date_index=ref_date_index, **kwargs)

    def load_forcings_state(self, *, dates: list[Date], current_state: State) -> State:
        """Load the forcings state for the given variables and dates.

        Parameters
        ----------
        dates : List[Date]
            List of dates for which to load the forcings.
        current_state : State
            The current state of the input.

        Returns
        -------
        State
            The loaded forcings state.
        """

        return self._load_forcings_state(
            self._fieldlist,
            dates=dates,
            current_state=current_state,
        )

    def default_initial_date(self) -> datetime:
        # most recent valid datetime from the fieldlist
        return self._fieldlist.order_by(**{"time.valid_datetime": "ascending"})[-1].time.valid_datetime()

    @cached_property
    def _fieldlist(self) -> FieldList:
        """Get the input fieldlist from the file or collection."""
        path = self.path

        # Case 1: explicit glob pattern
        if glob.has_magic(path):
            matches = glob.glob(path, recursive=True)
            files = [p for p in matches if os.path.isfile(p)]
            if not files:
                LOG.warning("No files matched pattern %r", path)
                return FieldList()  # type: ignore[reportReturnType]
            return FieldList.from_source("file", sorted(files))  # type: ignore[reportReturnType]

        # Case 2: directory path -> search for files recursively
        if os.path.isdir(path):
            files = []
            for pat in self.patterns:
                files.extend(glob.glob(os.path.join(path, "**", pat), recursive=True))
            files = [f for f in sorted(set(files)) if os.path.isfile(f)]
            if not files:
                LOG.warning("Directory %r contains no files which match patterns %r", path, self.patterns)
                return FieldList()  # type: ignore[reportReturnType]
            return FieldList.from_source("file", files)  # type: ignore[reportReturnType]

        # Case 3: single file path
        try:
            if os.path.getsize(path) == 0:
                LOG.warning("File %r is empty", path)
                return FieldList()  # type: ignore[reportReturnType]
        except FileNotFoundError:
            LOG.warning("Path %r not found", path)
            return FieldList()  # type: ignore[reportReturnType]

        return FieldList.from_source("file", path)  # type: ignore[reportReturnType]
