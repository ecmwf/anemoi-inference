# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime
import logging
from collections.abc import Generator

from anemoi.utils.dates import frequency_to_timedelta as to_timedelta

from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.metadata import Metadata
from anemoi.inference.output import Output
from anemoi.inference.outputs import create_output
from anemoi.inference.runner import Runner

from . import runner_registry

LOG = logging.getLogger(__name__)


def snapshot_spacing(offsets: list[datetime.timedelta]) -> datetime.timedelta | None:
    """Gap between the valid times of one model call.

    Parameters
    ----------
    offsets : list[datetime.timedelta]
        The output offsets of one model call.

    Returns
    -------
    datetime.timedelta | None
        The gap between successive offsets, or ``None`` for a single snapshot.

    Raises
    ------
    ValueError
        If the offsets are not evenly spaced.
    """
    if len(offsets) < 2:
        return None

    spacings = {later - earlier for earlier, later in zip(offsets, offsets[1:])}
    if len(spacings) > 1:
        raise ValueError(
            f"The output offsets {[str(offset) for offset in offsets]} are not evenly spaced, so the "
            "downscaling window cannot be derived. Set `runner: {spatial_downscaler: {window: ...}}`."
        )

    return spacings.pop()


def resolve_window(offsets: list[datetime.timedelta], configured: str | None) -> datetime.timedelta:
    """Decide how far to advance between two successive model calls.

    Training does not determine this, as it draws overlapping windows at the dataset frequency.
    With several snapshots per call it defaults to tiling the span the model was trained on,
    ``len(offsets) * spacing``. With a single snapshot it has to be configured.

    Parameters
    ----------
    offsets : list[datetime.timedelta]
        The output offsets of one model call.
    configured : str | None
        The configured window, e.g. ``"12h"``, or ``None`` to derive it from the offsets.

    Returns
    -------
    datetime.timedelta
        The window.

    Raises
    ------
    ValueError
        If the window cannot be derived, is not positive, or makes successive calls overlap.
    """
    spacing = snapshot_spacing(offsets)

    if configured is None:
        if spacing is None:
            raise ValueError(
                "The spatial downscaler runner cannot derive how far to advance between windows: the model was "
                "trained on a single snapshot, so the checkpoint does not record how often to apply it. "
                "Set `runner: {spatial_downscaler: {window: 6h}}`."
            )
        return len(offsets) * spacing

    window = to_timedelta(configured)
    if window <= datetime.timedelta(0):
        raise ValueError(f"The downscaling window must be positive, got {configured!r}.")

    if spacing is not None:
        covered = offsets[-1] - offsets[0] + spacing
        if window < covered:
            raise ValueError(
                f"A window of {window} is shorter than the {covered} covered by one model call "
                f"({len(offsets)} snapshots at {spacing}), so successive windows would write the same valid time twice."
            )
        if window % spacing:
            LOG.warning(
                "The downscaling window %s is not a multiple of the %s snapshot spacing, so the output times "
                "will not be evenly spaced.",
                window,
                spacing,
            )

    return window


@runner_registry.register("spatial_downscaler")
class SpatialDownscalerRunner(Runner):
    """A runner for a spatial downscaler.

    A spatial downscaler maps the input datasets onto the output datasets at the *same* valid times:
    its input and output offsets are equal and its timestep is zero. It is not autoregressive: no
    output is fed back, and each model call (window) reads its inputs afresh at its own dates.

    Datasets without output variables (e.g. the coarse fields) are input only and get no output.
    The forecast loop of :class:`Runner` is reused; only the timing differs. Each call advances by
    ``window``, and the initial state is never written, as the first offset is itself a prediction.

    Parameters
    ----------
    config : RunConfiguration
        The run configuration.
    window : str | None, optional
        How far to advance between two successive model calls, e.g. ``"12h"``. With several snapshots per
        call it defaults to the span the model was trained on; with a single snapshot it has to be given,
        e.g. ``runner: {spatial_downscaler: {window: 6h}}``.
    """

    def __init__(self, config: RunConfiguration, *, window: str | None = None) -> None:
        super().__init__(config)

        self._check_downscaler()

        offsets = self.checkpoint.output_offsets
        self.window = resolve_window(offsets, window)
        self._set_timing(self.window, snapshot_spacing(offsets) or self.window)

        if "write_initial_state" in config.model_fields_set and config.write_initial_state:
            LOG.warning(
                "`write_initial_state` is ignored by the spatial downscaler runner: there is no initial state, "
                "the first offset is a prediction."
            )
        self.write_initial_state = False

        LOG.info(
            "Spatial downscaler: predicted=%s, input only=%s, window=%s, %s snapshot(s) per window at %s",
            [name for name, metadata in self.checkpoint.multi_dataset_metadata.items() if _is_predicted(metadata)],
            [name for name, metadata in self.checkpoint.multi_dataset_metadata.items() if not _is_predicted(metadata)],
            self.window,
            len(offsets),
            [str(offset) for offset in offsets],
        )

    def _check_downscaler(self) -> None:
        """Check that the checkpoint describes a spatial downscaler."""
        if not self.checkpoint.multi_dataset:
            raise ValueError("The spatial downscaler runner requires a multi-dataset checkpoint.")

        multi_metadata = self.checkpoint.multi_dataset_metadata

        if not any(_is_predicted(metadata) for metadata in multi_metadata.values()):
            raise ValueError("The checkpoint has no dataset with output variables, so there is nothing to downscale.")

        for name, metadata in multi_metadata.items():
            if len(metadata.prognostic_input_mask) or len(metadata.prognostic_output_mask):
                raise ValueError(
                    f"[{name}] A spatial downscaler has no prognostic variables: its outputs are never fed back."
                )
            if metadata.lagged != metadata.output_offsets:
                raise ValueError(
                    f"[{name}] The input offsets {[str(offset) for offset in metadata.lagged]} differ from the output "
                    f"offsets {[str(offset) for offset in metadata.output_offsets]}: a spatial downscaler predicts "
                    "the times it reads."
                )

        offsets = {name: tuple(metadata.lagged) for name, metadata in multi_metadata.items()}
        if len(set(offsets.values())) > 1:
            raise ValueError(f"The datasets have different input offsets: {offsets}.")

    def _set_timing(self, window: datetime.timedelta, timestep: datetime.timedelta) -> None:
        """Make the metadata describe the windows the runner advances by.

        The checkpoint records a timestep of zero, no rollout shift and no advance map. Instead:

        - ``rollout_shift`` is the window: the forecast loop, its step and the outputs' time axis follow it;
        - ``advance_map`` maps the dates of the next window onto the input rows one to one, so every dynamic
          forcing is read afresh (there are no prognostics to copy);
        - ``timestep`` is the time between successive downscaled valid times.
        """
        # MultiDatasetMetadata defines these properties itself, so a metadata base class (RunnerClasses.metadata)
        # cannot override them. Set their cached values instead.
        for metadata in self.checkpoint.multi_dataset_metadata.values():
            metadata.__dict__["rollout_shift"] = window
            metadata.__dict__["timestep"] = timestep
            metadata.__dict__["advance_map"] = {
                "inin": [],
                "outin": [(row, row) for row in range(metadata.multi_step_input)],
            }

    def forecast_stepper(
        self, start_date: datetime.datetime, lead_time: datetime.timedelta
    ) -> Generator[tuple[datetime.timedelta, list[datetime.datetime], list[datetime.datetime], bool], None, None]:
        """Generate the step and dates of each window.

        Parameters
        ----------
        start_date : datetime.datetime
            Date of the last input step of the first window.
        lead_time : datetime.timedelta
            Lead time to downscale.

        Returns
        -------
        step : datetime.timedelta
            Time from the start of the first window to the end of this window.
        valid_dates : list[datetime.datetime]
            Valid dates of this window's outputs.
        next_dates : list[datetime.datetime]
            Dates of the next window's inputs.
        is_last_step : bool
            True for the last window.
        """
        lagged = self.checkpoint.lagged
        window_start = start_date - lagged[-1]

        for s, (step, valid_dates, _, is_last_step) in enumerate(super().forecast_stepper(window_start, lead_time)):
            next_start = window_start + (s + 1) * self.window
            yield step, valid_dates, [next_start + offset for offset in lagged], is_last_step

    def create_output(self, dataset_name: str, metadata: Metadata) -> Output:
        if not _is_predicted(metadata):
            return create_output(self, "none", metadata)

        return super().create_output(dataset_name, metadata)


def _is_predicted(metadata: Metadata) -> bool:
    return bool(metadata.output_tensor_index_to_variable)
