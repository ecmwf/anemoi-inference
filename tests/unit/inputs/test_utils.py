# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from datetime import datetime

import pytest

from anemoi.inference.inputs.utils import convert_dates_to_steps
from anemoi.inference.inputs.utils import request_datetimes


@pytest.mark.parametrize(
    ("dates", "base", "steps"),
    [
        pytest.param(["2024-06-01T00", "2024-06-01T06"], "2024-06-01T00", [0, 6], id="base date with set"),
        (["2024-06-01T12:00:00", "2024-06-01T18:00:00"], "2024-06-01T06:00:00", [6, 12]),
        (["2024-06-01T12:00:00", "2024-06-02T18:00:00"], "2024-06-01T06:00:00", [6, 36]),
    ],
)
def test_convert_dates_to_steps(dates, base, steps):
    assert convert_dates_to_steps(dates, base) == steps


def test_convert_dates_to_steps_negative():
    assert convert_dates_to_steps(["2024-06-01T00"], "2024-06-01T06") == [-6]

    with pytest.raises(ValueError, match=r"2024-06-01T00:00:00.*negative steps"):
        convert_dates_to_steps(["2024-06-01T00", "2024-06-01T12"], "2024-06-01T06", allow_negative=False)

    assert convert_dates_to_steps(["2024-06-01T06"], "2024-06-01T06", allow_negative=False) == [0]


def test_request_datetimes_is_the_date_time_product_sorted():
    request = {"date": ["2024-06-02", "2024-06-01"], "time": ["1200", "0000"]}

    assert request_datetimes(request) == [
        datetime(2024, 6, 1, 0),
        datetime(2024, 6, 1, 12),
        datetime(2024, 6, 2, 0),
        datetime(2024, 6, 2, 12),
    ]


def test_request_datetimes_exact_datetimes_across_midnight():
    # The exact datetimes of a window across midnight, not the date x time product (which adds 2024-05-31T00)
    request = {
        "date": ["2024-05-31", "2024-06-01"],
        "time": ["0000", "1800"],
        "_datetimes": ["2024-06-01T00:00:00", "2024-05-31T18:00:00"],
    }

    assert request_datetimes(request) == [datetime(2024, 5, 31, 18), datetime(2024, 6, 1, 0)]
