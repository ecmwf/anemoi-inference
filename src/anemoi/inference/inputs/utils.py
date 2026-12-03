# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

import itertools
from datetime import datetime

from earthkit.data.utils.dates import to_datetime

from anemoi.inference.types import DataRequest
from anemoi.inference.types import Date


def convert_dates_to_steps(dates: list[Date], base_date: Date, *, allow_negative: bool = True) -> list[int]:
    """Convert a list of dates to steps.

    Parameters
    ----------
    dates : list[Date]
        List of dates to convert.
    base_date : Date
        The base date to which the steps are calculated.
    allow_negative : bool, optional
        If False, raise a ValueError when a date is before the base date.

    Returns
    -------
    list[int]
        The list of steps in hours.
    """
    if not dates:
        raise ValueError("The list of dates is empty.")
    base = to_datetime(base_date)
    datetimes = [to_datetime(date) for date in dates]
    steps = [int((dt - base).total_seconds() // 3600) for dt in datetimes]

    if not allow_negative and any(step < 0 for step in steps):
        early = [dt.isoformat() for dt, step in zip(datetimes, steps) if step < 0]
        raise ValueError(f"Dates {early} are before the base date {base.isoformat()}, giving negative steps.")

    return steps


def request_datetimes(request: DataRequest) -> list[datetime]:
    """Return the sorted distinct datetimes of a request, the ``date`` x ``time`` product or its ``_datetimes``.

    Parameters
    ----------
    request : DataRequest
        A request with ``date`` and ``time`` (scalars or lists).

    Returns
    -------
    list[datetime]
        The sorted, distinct datetimes.
    """
    if "_datetimes" in request:
        return sorted({to_datetime(d) for d in request["_datetimes"]})

    dates, times = request["date"], request["time"]
    if not isinstance(dates, (list, tuple, set)):
        dates = [dates]
    if not isinstance(times, (list, tuple, set)):
        times = [times]

    return sorted({to_datetime(f"{d}T{t}") for d, t in itertools.product(dates, times)})
