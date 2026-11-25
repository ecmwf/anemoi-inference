# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime
import os
import re
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from anemoi.inference.decorators import supports_parallel_output
from anemoi.inference.outputs.parallel import (
    VALID_CHUNK_STRATEGIES,
    Chunker,
    MessageType,
    ParallelOutput,
    _detach_tensors,
    _sanitise_state,
)
from anemoi.inference.outputs.printer import PrinterOutput

# ── helpers ───────────────────────────────────────────────────────────────────


def _make_state(n_fields, extra=None):
    state = {
        "fields": {f"field_{i}": np.array([float(i)]) for i in range(n_fields)},
        "date": "2020-01-01",
    }
    if extra:
        state.update(extra)
    return state


def _make_typed_variables(n_fields, **attrs):
    """Build a ``{name: Variable-like}`` mapping matching ``_make_state`` field names.

    The chunker only ever reads attributes off the variable objects via
    ``getattr(meta, key, None)``, so a lightweight ``SimpleNamespace`` is a faithful
    stand-in for :class:`anemoi.transform.variables.Variable` here. Per-field
    attribute values can be supplied as ``attr=[v0, v1, ...]`` lists.
    """
    typed = {}
    for i in range(n_fields):
        kwargs = {k: v[i] for k, v in attrs.items()}
        typed[f"field_{i}"] = SimpleNamespace(**kwargs)
    return typed


def _make_context_and_metadata(typed_variables=None):
    context = MagicMock()
    context.reference_date = "2020-01-01"
    context.typed_variables = {}
    context.output_frequency = None
    context.allow_nans = False

    metadata = MagicMock()
    metadata.dataset_name = "test"
    metadata.dataset_view.data.typed_variables.return_value = typed_variables if typed_variables is not None else {}
    return context, metadata


# ── PrinterOutput helpers for correctness tests ──────────────────────────────
#
# PrinterOutput writes human-readable text lines of the form:
#   field_0   shape=(1,) min=0                  max=0
# We parse those lines to recover (field_name, min, max) records.

_FIELD_LINE_RE = re.compile(r"^\s{4}(\S+)\s+shape=\S+\s+min=(\S+)\s+max=(\S+)")


def _parse_printer_output(path: Path) -> list[dict]:
    """Extract {name, min, max} records from a PrinterOutput text file."""
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        m = _FIELD_LINE_RE.match(line)
        if m:
            records.append({"name": m.group(1), "min": float(m.group(2)), "max": float(m.group(3))})
    return records


def _collect_all_printer_records(base_path: Path, num_writers: int) -> list[dict]:
    """Read and merge printer records from all per-writer text files."""
    records = []
    for i in range(num_writers):
        p = base_path.with_stem(base_path.stem + f"_w{i}")
        records.extend(_parse_printer_output(p))
    return records


# ── Sequential vs Parallel correctness tests ─────────────────────────────────


def _run_sequential(context, metadata, path, states):
    """Write states through a plain PrinterOutput (no parallelism)."""
    output = PrinterOutput(context, metadata, path=str(path), max_lines=0)
    output.open(states[0])
    for state in states:
        output.write_state(state)
    output.close()
    return _parse_printer_output(path)


def _run_parallel(context, metadata, path, states, num_writers, chunk_strategy=None):
    """Write states through ParallelOutput wrapping PrinterOutput."""
    config = {"printer": {"path": str(path), "max_lines": 0}}
    kwargs = {}
    if chunk_strategy is not None:
        kwargs["chunk_strategy"] = chunk_strategy
    po = ParallelOutput(context, metadata, output=config, num_writers=num_writers, **kwargs)
    po.open(states[0])
    for state in states:
        po.write_state(state)
    po.close()
    return _collect_all_printer_records(path, num_writers)


def _records_equal(seq_records, par_records):
    """Compare two record lists ignoring order (parallel output reorders fields)."""

    def key(r):
        return (r["name"], r["min"], r["max"])

    return sorted(seq_records, key=key) == sorted(par_records, key=key)


class TestParallelOutputCorrectness:
    """End-to-end correctness tests: parallel output must produce the same
    field names and values as sequential output (via PrinterOutput files).
    """

    def test_single_writer_matches_sequential(self, tmp_path):
        context, metadata = _make_context_and_metadata()
        states = [_make_state(6, {"step": datetime.timedelta(hours=h)}) for h in range(3)]

        seq = _run_sequential(context, metadata, tmp_path / "seq.txt", states)
        par = _run_parallel(context, metadata, tmp_path / "par.txt", states, num_writers=1)

        assert _records_equal(seq, par), f"single writer mismatch:\nseq={seq}\npar={par}"

    def test_two_writers_covers_all_fields(self, tmp_path):
        context, metadata = _make_context_and_metadata()
        states = [_make_state(8, {"step": datetime.timedelta(hours=h)}) for h in range(2)]

        seq = _run_sequential(context, metadata, tmp_path / "seq.txt", states)
        par = _run_parallel(context, metadata, tmp_path / "par.txt", states, num_writers=2)

        assert _records_equal(seq, par), "2-writer parallel output differs from sequential"

    def test_four_writers_covers_all_fields(self, tmp_path):
        context, metadata = _make_context_and_metadata()
        states = [_make_state(12, {"step": datetime.timedelta(hours=h)}) for h in range(4)]

        seq = _run_sequential(context, metadata, tmp_path / "seq.txt", states)
        par = _run_parallel(context, metadata, tmp_path / "par.txt", states, num_writers=4)

        assert _records_equal(seq, par), "4-writer parallel output differs from sequential"

    def test_uneven_field_count(self, tmp_path):
        """7 fields / 3 writers: last writer gets fewer fields."""
        context, metadata = _make_context_and_metadata()
        states = [_make_state(7, {"step": datetime.timedelta(hours=h)}) for h in range(2)]

        seq = _run_sequential(context, metadata, tmp_path / "seq.txt", states)
        par = _run_parallel(context, metadata, tmp_path / "par.txt", states, num_writers=3)

        assert _records_equal(seq, par), "uneven split: parallel output differs from sequential"

    def test_no_duplicate_fields_across_writers(self, tmp_path):
        """Each field name must appear exactly once across all writer files per step."""
        context, metadata = _make_context_and_metadata()
        states = [_make_state(6, {"step": datetime.timedelta(hours=h)}) for h in range(3)]

        base = tmp_path / "par.txt"
        _run_parallel(context, metadata, base, states, num_writers=3)
        all_records = _collect_all_printer_records(base, 3)

        # Count occurrences of each field name
        from collections import Counter

        counts = Counter(r["name"] for r in all_records)
        n_steps = len(states)
        for name, count in counts.items():
            assert count == n_steps, f"Field {name!r} appears {count} times, expected {n_steps}"

    def test_field_values_preserved(self, tmp_path):
        """Min/max values written by parallel output must match sequential output."""
        context, metadata = _make_context_and_metadata()
        states = [_make_state(4, {"step": datetime.timedelta(hours=h)}) for h in range(2)]

        seq = _run_sequential(context, metadata, tmp_path / "seq.txt", states)
        par = _run_parallel(context, metadata, tmp_path / "par.txt", states, num_writers=2)

        seq_map = {r["name"]: (r["min"], r["max"]) for r in seq}
        par_map = {r["name"]: (r["min"], r["max"]) for r in par}

        assert seq_map == par_map, "field values differ between sequential and parallel"

    def test_each_writer_produces_its_own_file(self, tmp_path):
        context, metadata = _make_context_and_metadata()
        states = [_make_state(4, {"step": datetime.timedelta(hours=0)})]
        base = tmp_path / "out.txt"

        _run_parallel(context, metadata, base, states, num_writers=3)

        for i in range(3):
            p = base.with_stem(base.stem + f"_w{i}")
            assert p.exists(), f"Writer {i} did not produce a file at {p}"

    def test_by_size_strategy_matches_sequential(self, tmp_path):
        context, metadata = _make_context_and_metadata()
        states = [_make_state(7, {"step": datetime.timedelta(hours=h)}) for h in range(2)]

        seq = _run_sequential(context, metadata, tmp_path / "seq.txt", states)
        par = _run_parallel(
            context,
            metadata,
            tmp_path / "par.txt",
            states,
            num_writers=2,
            chunk_strategy={"by_size": {"fields_per_chunk": 2}},
        )

        assert _records_equal(seq, par), "by_size strategy differs from sequential"

    def test_by_metadata_strategy_matches_sequential(self, tmp_path):
        typed = _make_typed_variables(6, levtype=["sfc", "pl", "sfc", "pl", "sfc", "pl"])
        context, metadata = _make_context_and_metadata(typed)
        states = [_make_state(6, {"step": datetime.timedelta(hours=h)}) for h in range(2)]

        seq = _run_sequential(context, metadata, tmp_path / "seq.txt", states)
        par = _run_parallel(
            context,
            metadata,
            tmp_path / "par.txt",
            states,
            num_writers=2,
            chunk_strategy={"by_metadata": {"keys": ["levtype"]}},
        )

        assert _records_equal(seq, par), "by_metadata strategy differs from sequential"


# ── _detach_tensors ───────────────────────────────────────────────────────────


class TestDetachTensors:
    def test_passthrough_when_no_torch(self):
        obj = {"a": 1, "b": [2, 3]}
        assert _detach_tensors(obj) == obj

    def test_dict_recursed(self):
        d = {"x": 1.0, "nested": {"y": 2.0}}
        assert _detach_tensors(d) == d

    def test_list_recursed(self):
        lst = [1, 2, [3, 4]]
        assert _detach_tensors(lst) == lst

    def test_tuple_preserved_as_tuple(self):
        t = (1, 2, 3)
        result = _detach_tensors(t)
        assert isinstance(result, tuple)
        assert result == t

    def test_torch_tensor_converted(self):
        pytest.importorskip("torch")
        import torch

        tensor = torch.tensor([1.0, 2.0, 3.0])
        result = _detach_tensors(tensor)
        import numpy as np

        assert isinstance(result, np.ndarray)
        assert list(result) == pytest.approx([1.0, 2.0, 3.0])

    def test_tensor_inside_dict(self):
        pytest.importorskip("torch")
        import numpy as np
        import torch

        state = {"values": torch.tensor([4.0, 5.0])}
        result = _detach_tensors(state)
        assert isinstance(result["values"], np.ndarray)


class TestDetachTensorsSnapshot:
    """``mp.Queue.put`` pickles in a background thread *after* it returns, so arrays must be snapshotted.

    Regression test for hourly accumulated fields (e.g. ``tp``) being written with the values of a
    later step because the ``Accumulate`` post-processor modifies its buffer in place.
    """

    def test_numpy_array_is_copied(self):
        arr = np.arange(5, dtype=np.float32)
        result = _detach_tensors({"fields": {"tp": arr}})["fields"]["tp"]
        assert result is not arr
        assert not np.shares_memory(result, arr)
        arr += 100  # later in-place modification by the caller must not leak into the snapshot
        assert list(result) == [0, 1, 2, 3, 4]

    def test_cpu_tensor_does_not_share_memory(self):
        torch = pytest.importorskip("torch")
        tensor = torch.arange(5, dtype=torch.float32)
        result = _detach_tensors(tensor)
        tensor += 100
        assert list(result) == [0, 1, 2, 3, 4]

    def test_sanitise_state_snapshots_accumulator(self):
        from anemoi.inference.post_processors.accumulate import Accumulate

        context = SimpleNamespace()
        metadata = SimpleNamespace(dataset_name="data", accumulations=["tp"])
        acc = Accumulate(context, metadata, accumulations=["tp"])

        state = {"fields": {"tp": np.ones(4, dtype=np.float32)}, "date": datetime.datetime(2026, 1, 1)}
        first = _sanitise_state(acc.process(state))
        state = {"fields": {"tp": np.ones(4, dtype=np.float32)}, "date": datetime.datetime(2026, 1, 1)}
        acc.process(state)  # the next step is accumulated before the first one is pickled
        assert list(first["fields"]["tp"]) == [1, 1, 1, 1]


# ── _sanitise_state ───────────────────────────────────────────────────────────


class TestSanitiseState:
    def test_unpicklable_keys_removed(self):
        state = _make_state(2, {"_grib_templates_for_output": "x", "_input": "y"})
        result = _sanitise_state(state)
        assert "_grib_templates_for_output" not in result
        assert "_input" not in result

    def test_other_keys_preserved(self):
        state = _make_state(2, {"date": "2020-01-01", "step": 6})
        result = _sanitise_state(state)
        assert result["date"] == "2020-01-01"
        assert result["step"] == 6

    def test_original_not_mutated(self):
        state = _make_state(2, {"_grib_templates_for_output": "x"})
        original_keys = set(state.keys())
        _sanitise_state(state)
        assert set(state.keys()) == original_keys

    def test_absent_unpicklable_keys_ignored(self):
        state = _make_state(2)
        result = _sanitise_state(state)
        assert "fields" in result


# ── Chunker.by_worker ─────────────────────────────────────────────────────────


def _chunk_field_sets(chunker_fn, state):
    """Return the list of field-name sets produced by a chunking function."""
    return [set(chunk["fields"].keys()) for chunk in chunker_fn(state)]


class TestChunkerByWorker:
    def test_single_worker_yields_one_full_chunk(self):
        chunker = Chunker({}, num_writers=1)
        chunks = list(chunker.by_worker()(_make_state(6)))
        assert len(chunks) == 1
        assert list(chunks[0]["fields"].keys()) == [f"field_{i}" for i in range(6)]

    def test_yields_one_chunk_per_worker(self):
        chunker = Chunker({}, num_writers=3)
        chunks = list(chunker.by_worker()(_make_state(6)))
        assert len(chunks) == 3

    def test_two_workers_split_evenly(self):
        chunker = Chunker({}, num_writers=2)
        c0, c1 = list(chunker.by_worker()(_make_state(6)))
        assert list(c0["fields"].keys()) == ["field_0", "field_1", "field_2"]
        assert list(c1["fields"].keys()) == ["field_3", "field_4", "field_5"]

    def test_chunks_cover_all_fields(self):
        state = _make_state(10)
        sets = _chunk_field_sets(Chunker({}, num_writers=4).by_worker(), state)
        assert set().union(*sets) == set(state["fields"].keys())

    def test_chunks_are_disjoint(self):
        state = _make_state(12)
        sets = _chunk_field_sets(Chunker({}, num_writers=4).by_worker(), state)
        seen = set()
        for s in sets:
            assert seen.isdisjoint(s)
            seen |= s

    def test_uneven_split(self):
        state = _make_state(7)
        sizes = [len(s) for s in _chunk_field_sets(Chunker({}, num_writers=3).by_worker(), state)]
        assert sum(sizes) == 7
        assert sizes == [3, 3, 1]

    def test_more_workers_than_fields_gives_empty_chunks(self):
        state = _make_state(2)
        sizes = [len(s) for s in _chunk_field_sets(Chunker({}, num_writers=4).by_worker(), state)]
        assert sum(sizes) == 2
        # 4 chunks are always yielded, one per worker, some empty
        assert len(sizes) == 4
        assert sizes.count(0) == 2

    def test_non_field_keys_preserved_in_all_chunks(self):
        state = _make_state(6, {"step": 12, "date": "2020-01-01"})
        for chunk in Chunker({}, num_writers=3).by_worker()(state):
            assert chunk["step"] == 12
            assert chunk["date"] == "2020-01-01"

    def test_chunk_is_shallow_copy_of_state(self):
        state = _make_state(4)
        chunk = next(Chunker({}, num_writers=2).by_worker()(state))
        assert chunk is not state
        assert chunk["fields"] is not state["fields"]


# ── Chunker.by_size ───────────────────────────────────────────────────────────


class TestChunkerBySize:
    def test_exact_multiple(self):
        state = _make_state(6)
        sizes = [len(s) for s in _chunk_field_sets(Chunker({}, num_writers=2).by_size(2), state)]
        assert sizes == [2, 2, 2]

    def test_remainder_in_last_chunk(self):
        state = _make_state(7)
        sizes = [len(s) for s in _chunk_field_sets(Chunker({}, num_writers=2).by_size(3), state)]
        assert sizes == [3, 3, 1]

    def test_chunk_larger_than_num_fields(self):
        state = _make_state(4)
        chunks = list(Chunker({}, num_writers=2).by_size(10)(state))
        assert len(chunks) == 1
        assert len(chunks[0]["fields"]) == 4

    def test_size_one(self):
        state = _make_state(3)
        sizes = [len(s) for s in _chunk_field_sets(Chunker({}, num_writers=2).by_size(1), state)]
        assert sizes == [1, 1, 1]

    def test_chunks_cover_all_fields_in_order(self):
        state = _make_state(5)
        names = []
        for chunk in Chunker({}, num_writers=2).by_size(2)(state):
            names.extend(chunk["fields"].keys())
        assert names == [f"field_{i}" for i in range(5)]

    def test_non_field_keys_preserved(self):
        state = _make_state(4, {"step": 12})
        for chunk in Chunker({}, num_writers=2).by_size(2)(state):
            assert chunk["step"] == 12


# ── Chunker.by_metadata ───────────────────────────────────────────────────────


class TestChunkerByMetadata:
    def test_groups_by_single_key(self):
        # levtype: sfc, sfc, pl, pl -> two groups
        typed = _make_typed_variables(4, levtype=["sfc", "sfc", "pl", "pl"])
        chunker = Chunker(typed, num_writers=2)
        sets = _chunk_field_sets(chunker.by_metadata(["levtype"]), _make_state(4))
        assert {frozenset(s) for s in sets} == {
            frozenset({"field_0", "field_1"}),
            frozenset({"field_2", "field_3"}),
        }

    def test_groups_by_multiple_keys(self):
        typed = _make_typed_variables(
            4,
            levtype=["pl", "pl", "pl", "pl"],
            level=[500, 500, 850, 850],
        )
        chunker = Chunker(typed, num_writers=2)
        sets = _chunk_field_sets(chunker.by_metadata(["levtype", "level"]), _make_state(4))
        assert {frozenset(s) for s in sets} == {
            frozenset({"field_0", "field_1"}),
            frozenset({"field_2", "field_3"}),
        }

    def test_all_same_metadata_single_group(self):
        typed = _make_typed_variables(4, levtype=["sfc", "sfc", "sfc", "sfc"])
        chunker = Chunker(typed, num_writers=2)
        chunks = list(chunker.by_metadata(["levtype"])(_make_state(4)))
        assert len(chunks) == 1
        assert len(chunks[0]["fields"]) == 4

    def test_all_distinct_metadata_one_group_each(self):
        typed = _make_typed_variables(3, level=[100, 200, 300])
        chunker = Chunker(typed, num_writers=2)
        sizes = [len(s) for s in _chunk_field_sets(chunker.by_metadata(["level"]), _make_state(3))]
        assert sizes == [1, 1, 1]

    def test_covers_all_fields(self):
        typed = _make_typed_variables(4, levtype=["sfc", "pl", "sfc", "pl"])
        chunker = Chunker(typed, num_writers=2)
        sets = _chunk_field_sets(chunker.by_metadata(["levtype"]), _make_state(4))
        assert set().union(*sets) == {f"field_{i}" for i in range(4)}

    def test_max_groups_caps_number_of_chunks(self):
        # 4 distinct levels -> 4 groups, capped to 2
        typed = _make_typed_variables(4, level=[100, 200, 300, 400])
        chunker = Chunker(typed, num_writers=2)
        sets = _chunk_field_sets(chunker.by_metadata(["level"], max_groups=2), _make_state(4))
        assert len(sets) == 2
        # every field still present exactly once
        assert set().union(*sets) == {f"field_{i}" for i in range(4)}
        seen = set()
        for s in sets:
            assert seen.isdisjoint(s)
            seen |= s

    def test_max_groups_larger_than_groups_is_noop(self):
        typed = _make_typed_variables(4, levtype=["sfc", "sfc", "pl", "pl"])
        chunker = Chunker(typed, num_writers=2)
        sets = _chunk_field_sets(chunker.by_metadata(["levtype"], max_groups=10), _make_state(4))
        assert len(sets) == 2

    def test_missing_attribute_treated_as_none(self):
        # field_0 has no 'level' attribute -> grouped under None; field_1 has level 500
        typed = {
            "field_0": SimpleNamespace(),
            "field_1": SimpleNamespace(level=500),
        }
        chunker = Chunker(typed, num_writers=2)
        sets = _chunk_field_sets(chunker.by_metadata(["level"]), _make_state(2))
        assert {frozenset(s) for s in sets} == {
            frozenset({"field_0"}),
            frozenset({"field_1"}),
        }

    def test_result_is_cached(self):
        typed = _make_typed_variables(2, levtype=["sfc", "pl"])
        chunker = Chunker(typed, num_writers=2)
        field_names = ("field_0", "field_1")
        first = chunker._grouped_fields_by_metadata(field_names, ("levtype",))
        second = chunker._grouped_fields_by_metadata(field_names, ("levtype",))
        assert first is second

    def test_field_absent_from_typed_variables_is_not_dropped(self):
        # Only field_0 has metadata; field_1 is context-defined (absent from typed variables). It must still be chunked, grouped under None.
        typed = {"field_0": SimpleNamespace(levtype="pl")}
        chunker = Chunker(typed, num_writers=2)
        sets = _chunk_field_sets(chunker.by_metadata(["levtype"]), _make_state(2))
        assert set().union(*sets) == {"field_0", "field_1"}
        assert {frozenset(s) for s in sets} == {
            frozenset({"field_0"}),
            frozenset({"field_1"}),
        }

    def test_all_fields_covered_when_none_have_metadata(self):
        # No field has metadata at all -> single None group with every field.
        chunker = Chunker({}, num_writers=2)
        state = _make_state(4)
        chunks = list(chunker.by_metadata(["levtype"])(state))
        assert len(chunks) == 1
        assert set(chunks[0]["fields"].keys()) == set(state["fields"].keys())

    def test_no_empty_chunks_when_typed_variables_has_extra_fields(self):
        # The typed variables references fields not present in the state; those metadata-only groups must not produce empty chunks.
        typed = _make_typed_variables(6, levtype=["sfc", "sfc", "pl", "pl", "ml", "ml"])
        chunker = Chunker(typed, num_writers=2)
        # state only contains the first two fields (both "sfc")
        state = _make_state(2)
        chunks = list(chunker.by_metadata(["levtype"])(state))
        assert all(len(c["fields"]) > 0 for c in chunks)
        assert len(chunks) == 1
        assert set(chunks[0]["fields"].keys()) == {"field_0", "field_1"}

    def test_grouping_driven_by_state_fields(self):
        # A field's group is determined by looking up its metadata for the
        # fields actually in the state, not by iterating typed_variables.
        typed = _make_typed_variables(4, levtype=["sfc", "pl", "sfc", "pl"])
        chunker = Chunker(typed, num_writers=2)
        # only field_1 (pl) and field_2 (sfc) are in the state
        state = {
            "fields": {"field_1": np.array([1.0]), "field_2": np.array([2.0])},
            "date": "2020-01-01",
        }
        sets = _chunk_field_sets(chunker.by_metadata(["levtype"]), state)
        assert {frozenset(s) for s in sets} == {
            frozenset({"field_1"}),
            frozenset({"field_2"}),
        }


# ── ParallelOutput (unit, no subprocesses) ────────────────────────────────────


def _make_parallel_output(num_writers=2, chunking_func=None):
    context, metadata = _make_context_and_metadata()
    po = ParallelOutput.__new__(ParallelOutput)
    po.context = context
    po.metadata = metadata
    po.num_writers = num_writers
    po.output_config = {"recording": {"path": "out.json"}}
    po.kwargs = {}
    po._writers_running = True
    po._abort_finalizer = MagicMock()
    po._post_processor_confs = []
    po._write_step_zero = None
    po._output_frequency = None
    po.variables = None
    po.typed_variables = {}
    po.dataset_name = "test"
    po.reference_date = "2020-01-01"
    po._grib_templates_bytes_cache_key = None
    po._grib_templates_bytes_cache_value = None
    # default to one-chunk-per-worker, matching the "by_worker" strategy
    po.chunking_func = chunking_func or Chunker({}, num_writers).by_worker()
    return po


class TestParallelOutputDispatch:
    def _make_queues_and_processes(self, num_writers, alive=True):
        queues = [MagicMock() for _ in range(num_writers)]
        processes = [MagicMock() for _ in range(num_writers)]
        for p in processes:
            p.is_alive.return_value = alive
        return queues, processes

    def test_dispatch_puts_to_all_queues(self):
        po = _make_parallel_output(num_writers=3)
        po._queues, po._processes = self._make_queues_and_processes(3)
        po.dispatch_state_to_writers(_make_state(6), message=MessageType.STATE)
        for q in po._queues:
            q.put.assert_called_once()

    def test_dispatch_sends_correct_message_type(self):
        po = _make_parallel_output(num_writers=2)
        po._queues, po._processes = self._make_queues_and_processes(2)
        po.dispatch_state_to_writers(_make_state(4), message=MessageType.INITIAL_STATE)
        for q in po._queues:
            args, _ = q.put.call_args
            _, msg_type = args[0]
            assert msg_type == MessageType.INITIAL_STATE

    def test_each_writer_gets_disjoint_chunk(self):
        po = _make_parallel_output(num_writers=2)
        po._queues, po._processes = self._make_queues_and_processes(2)
        state = _make_state(4)
        po.dispatch_state_to_writers(state, message=MessageType.STATE)

        received = []
        for q in po._queues:
            args, _ = q.put.call_args
            payload, _ = args[0]
            received.append(set(payload["fields"].keys()))

        assert received[0].isdisjoint(received[1])
        assert received[0] | received[1] == set(state["fields"].keys())

    def test_write_state_calls_dispatch(self):
        po = _make_parallel_output(num_writers=1)
        po._queues, po._processes = self._make_queues_and_processes(1)
        po.write_state(_make_state(2))
        po._queues[0].put.assert_called_once()

    def test_write_initial_state_uses_correct_message_type(self):
        po = _make_parallel_output(num_writers=1)
        po._queues, po._processes = self._make_queues_and_processes(1)
        po.write_initial_state(_make_state(2))
        args, _ = po._queues[0].put.call_args
        _, msg_type = args[0]
        assert msg_type == MessageType.INITIAL_STATE

    def test_more_chunks_than_writers_round_robins(self):
        """When the strategy yields more chunks than writers, chunks are
        distributed round-robin (chunk i -> writer i % num_writers).
        """
        # by_size(1) on 5 fields with 2 writers => 5 chunks: w0,w1,w0,w1,w0
        po = _make_parallel_output(num_writers=2, chunking_func=Chunker({}, 2).by_size(1))
        po._queues, po._processes = self._make_queues_and_processes(2)
        state = _make_state(5)
        po.dispatch_state_to_writers(state, message=MessageType.STATE)

        assert po._queues[0].put.call_count == 3
        assert po._queues[1].put.call_count == 2

        received = set()
        for q in po._queues:
            for call in q.put.call_args_list:
                payload, _ = call.args[0]
                received |= set(payload["fields"].keys())
        assert received == set(state["fields"].keys())

    def test_all_fields_dispatched_exactly_once(self):
        po = _make_parallel_output(num_writers=3)
        po._queues, po._processes = self._make_queues_and_processes(3)
        state = _make_state(7)
        po.dispatch_state_to_writers(state, message=MessageType.STATE)

        from collections import Counter

        counts = Counter()
        for q in po._queues:
            for call in q.put.call_args_list:
                payload, _ = call.args[0]
                counts.update(payload["fields"].keys())
        assert set(counts) == set(state["fields"].keys())
        assert all(c == 1 for c in counts.values())

    def test_dead_writer_short_circuits_dispatch(self):
        po = _make_parallel_output(num_writers=2)
        po._queues, po._processes = self._make_queues_and_processes(2)
        po._processes[0].is_alive.return_value = False
        with pytest.raises(RuntimeError, match="Writer 0 is dead"):
            po.dispatch_state_to_writers(_make_state(4), message=MessageType.STATE)


class TestParallelOutputOpenMerge:
    """The OPEN message must arrive exactly once per writer, with that writer's
    chunks merged, so stateful backends see a single logical open() per step.
    """

    def _make_queues_and_processes(self, num_writers, alive=True):
        queues = [MagicMock() for _ in range(num_writers)]
        processes = [MagicMock() for _ in range(num_writers)]
        for p in processes:
            p.is_alive.return_value = alive
        return queues, processes

    def _received_per_writer(self, po):
        """Return list of (message_type, field-name set) per put call, per writer."""
        result = []
        for q in po._queues:
            calls = []
            for call in q.put.call_args_list:
                payload, msg_type = call.args[0]
                calls.append((msg_type, set(payload["fields"].keys())))
            result.append(calls)
        return result

    def test_open_sends_one_message_per_writer_even_with_more_chunks(self):
        # by_size(1) on 5 fields, 2 writers -> 5 chunks round-robin, but OPEN
        # must be merged into a single message per writer.
        po = _make_parallel_output(num_writers=2, chunking_func=Chunker({}, 2).by_size(1))
        po._queues, po._processes = self._make_queues_and_processes(2)
        po.dispatch_state_to_writers(_make_state(5), message=MessageType.OPEN)

        assert po._queues[0].put.call_count == 1
        assert po._queues[1].put.call_count == 1

    def test_open_merges_worker_chunks(self):
        po = _make_parallel_output(num_writers=2, chunking_func=Chunker({}, 2).by_size(1))
        po._queues, po._processes = self._make_queues_and_processes(2)
        state = _make_state(5)
        po.dispatch_state_to_writers(state, message=MessageType.OPEN)

        per_writer = self._received_per_writer(po)
        # chunks 0,2,4 -> writer 0 ; chunks 1,3 -> writer 1
        assert per_writer[0] == [(MessageType.OPEN, {"field_0", "field_2", "field_4"})]
        assert per_writer[1] == [(MessageType.OPEN, {"field_1", "field_3"})]

    def test_open_covers_all_fields_exactly_once(self):
        po = _make_parallel_output(num_writers=3, chunking_func=Chunker({}, 3).by_size(1))
        po._queues, po._processes = self._make_queues_and_processes(3)
        state = _make_state(7)
        po.dispatch_state_to_writers(state, message=MessageType.OPEN)

        from collections import Counter

        counts = Counter()
        for q in po._queues:
            assert q.put.call_count == 1  # one merged OPEN per writer
            payload, msg_type = q.put.call_args.args[0]
            assert msg_type == MessageType.OPEN
            counts.update(payload["fields"].keys())
        assert set(counts) == set(state["fields"].keys())
        assert all(c == 1 for c in counts.values())

    def test_open_by_worker_one_message_per_writer(self):
        po = _make_parallel_output(num_writers=2, chunking_func=Chunker({}, 2).by_worker())
        po._queues, po._processes = self._make_queues_and_processes(2)
        po.dispatch_state_to_writers(_make_state(4), message=MessageType.OPEN)
        for q in po._queues:
            assert q.put.call_count == 1
            _, msg_type = q.put.call_args.args[0]
            assert msg_type == MessageType.OPEN

    def test_open_checks_writer_alive(self):
        po = _make_parallel_output(num_writers=2, chunking_func=Chunker({}, 2).by_size(1))
        po._queues, po._processes = self._make_queues_and_processes(2)
        po._processes[1].is_alive.return_value = False
        with pytest.raises(RuntimeError, match="Writer 1 is dead"):
            po.dispatch_state_to_writers(_make_state(4), message=MessageType.OPEN)

    def test_open_method_dispatches_open_message(self):
        po = _make_parallel_output(num_writers=2)
        po._queues, po._processes = self._make_queues_and_processes(2)
        po._writers_running = True
        po.open(_make_state(4))
        for q in po._queues:
            assert q.put.call_count == 1
            _, msg_type = q.put.call_args.args[0]
            assert msg_type == MessageType.OPEN


class TestParallelOutputWriterAliveCheck:
    def test_dead_writer_raises_runtime_error(self):
        po = _make_parallel_output(num_writers=2)
        po._queues = [MagicMock(), MagicMock()]
        po._processes = [MagicMock(), MagicMock()]
        po._processes[0].is_alive.return_value = False
        with pytest.raises(RuntimeError, match="Writer 0 is dead"):
            po._check_writer_alive(0)

    def test_dead_writer_cancels_all_queues(self):
        po = _make_parallel_output(num_writers=2)
        po._queues = [MagicMock(), MagicMock()]
        po._processes = [MagicMock(), MagicMock()]
        po._processes[0].is_alive.return_value = False
        with pytest.raises(RuntimeError):
            po._check_writer_alive(0)
        for q in po._queues:
            q.cancel_join_thread.assert_called_once()

    def test_alive_writer_does_not_raise(self):
        po = _make_parallel_output(num_writers=1)
        po._queues = [MagicMock()]
        po._processes = [MagicMock()]
        po._processes[0].is_alive.return_value = True
        po._check_writer_alive(0)


class TestParallelOutputInit:
    def _make(self, **kwargs):
        context, metadata = _make_context_and_metadata()
        return ParallelOutput(context, metadata, **kwargs)

    def test_num_writers_zero_raises(self):
        with pytest.raises(ValueError, match="num_writers"):
            self._make(num_writers=0, output={"recording": {"path": "out.json"}})

    def test_num_writers_negative_raises(self):
        with pytest.raises(ValueError, match="num_writers"):
            self._make(num_writers=-1, output={"recording": {"path": "out.json"}})

    def test_default_num_writers_is_one(self):
        po = self._make(output={"recording": {"path": "out.json"}})
        assert po.num_writers == 1

    def test_output_config_stored(self):
        cfg = {"recording": {"path": "out.json"}}
        po = self._make(output=cfg)
        assert po.output_config == cfg

    def test_writers_not_running_at_init(self):
        po = self._make(output={"recording": {"path": "out.json"}})
        assert po._writers_running is False

    def test_repr(self):
        po = self._make(num_writers=2, output={"recording": {"path": "out.json"}})
        assert "ParallelOutput" in repr(po)
        assert "num_writers=2" in repr(po)


class _FakeProcess:
    """Stand-in for ``mp.Process`` that never spawns anything or sleeps.

    The process stays alive until ``join`` is called, unless ``hangs`` is set,
    in which case it only dies once ``terminate`` has been called.
    """

    def __init__(self, alive=True, hangs=False):
        self.alive = alive
        self.hangs = hangs
        self.join = MagicMock(side_effect=self._join)
        self.terminate = MagicMock(side_effect=self._terminate)

    def is_alive(self):
        return self.alive

    def _join(self, timeout=None):
        if not self.hangs:
            self.alive = False

    def _terminate(self):
        self.alive = False
        self.hangs = False


class TestParallelOutputWorkerTimeout:
    def _make(self, **kwargs):
        context, metadata = _make_context_and_metadata()
        kwargs.setdefault("output", {"recording": {"path": "out.json"}})
        return ParallelOutput(context, metadata, **kwargs)

    def _with_fake_writers(self, processes):
        po = _make_parallel_output(num_writers=len(processes))
        po._queues = [MagicMock() for _ in processes]
        po._processes = processes
        return po

    def test_default_worker_timeout(self):
        assert self._make().worker_timeout == 300

    @pytest.mark.parametrize("value", [-1, 0, 5])
    def test_valid_worker_timeout_stored(self, value):
        assert self._make(worker_timeout=value).worker_timeout == value

    @pytest.mark.parametrize("value", [-2, -100])
    def test_worker_timeout_below_minus_one_raises(self, value):
        with pytest.raises(ValueError, match="worker_timeout must be >= -1"):
            self._make(worker_timeout=value)

    def test_close_forwards_worker_timeout(self):
        po = self._with_fake_writers([_FakeProcess()])
        po.worker_timeout = 7
        po._terminate_all_writers = MagicMock()
        po.close()
        po._terminate_all_writers.assert_called_once_with(7)

    def test_close_does_nothing_when_writers_not_running(self):
        po = self._with_fake_writers([_FakeProcess()])
        po._writers_running = False
        po._terminate_all_writers = MagicMock()
        po.close()
        po._terminate_all_writers.assert_not_called()

    def test_close_joins_with_configured_timeout(self):
        processes = [_FakeProcess(), _FakeProcess()]
        po = self._with_fake_writers(processes)
        po.worker_timeout = 11
        po.close()
        for p in processes:
            p.join.assert_called_once_with(11)

    def test_terminate_sends_sentinel_to_live_writers_only(self):
        processes = [_FakeProcess(), _FakeProcess(alive=False)]
        po = self._with_fake_writers(processes)
        po._terminate_all_writers(5)
        po._queues[0].put.assert_called_once_with(("", MessageType.TERMINATE))
        po._queues[1].put.assert_not_called()

    def test_writer_exiting_within_timeout_is_not_terminated(self):
        processes = [_FakeProcess(), _FakeProcess()]
        po = self._with_fake_writers(processes)
        po._terminate_all_writers(5)  # must not raise
        for p in processes:
            p.join.assert_called_once_with(5)
            p.terminate.assert_not_called()
        assert po._writers_running is False

    def test_minus_one_joins_indefinitely_without_terminating(self):
        processes = [_FakeProcess(), _FakeProcess()]
        po = self._with_fake_writers(processes)
        po._terminate_all_writers(-1)  # must not raise
        for p in processes:
            p.join.assert_called_once_with(None)
            p.terminate.assert_not_called()

    def test_zero_timeout_is_finite_not_indefinite(self):
        process = _FakeProcess(hangs=True)
        po = self._with_fake_writers([process])
        with pytest.raises(RuntimeError):
            po._terminate_all_writers(0)
        # first join is the finite one, the second follows the forced terminate
        assert process.join.call_args_list[0].args == (0,)

    def test_hung_writer_is_forcibly_terminated_and_raises(self):
        process = _FakeProcess(hangs=True)
        po = self._with_fake_writers([process])
        with pytest.raises(RuntimeError, match="forcefully terminated"):
            po._terminate_all_writers(3)
        process.terminate.assert_called_once_with()
        # finite join first, then an unbounded join once the process has been terminated
        assert [c.args for c in process.join.call_args_list] == [(3,), ()]

    def test_only_hung_writers_are_terminated(self):
        healthy, hung = _FakeProcess(), _FakeProcess(hangs=True)
        po = self._with_fake_writers([healthy, hung])
        with pytest.raises(RuntimeError):
            po._terminate_all_writers(3)
        healthy.terminate.assert_not_called()
        hung.terminate.assert_called_once_with()

    def test_all_writers_are_handled_before_raising(self):
        # A hung first writer must not stop later writers from being joined
        hung, healthy = _FakeProcess(hangs=True), _FakeProcess()
        po = self._with_fake_writers([hung, healthy])
        with pytest.raises(RuntimeError):
            po._terminate_all_writers(3)
        healthy.join.assert_called_once_with(3)

    def test_close_raises_when_writer_hangs(self):
        process = _FakeProcess(hangs=True)
        po = self._with_fake_writers([process])
        po.worker_timeout = 2
        with pytest.raises(RuntimeError, match="forcefully terminated"):
            po.close()
        process.terminate.assert_called_once_with()


@pytest.mark.parametrize("in_child", [False, True], ids=["main", "mp-child"])
def test_unclosed_writers_do_not_block_exit(tmp_path, in_child):
    """A run that fails before close() must still exit, not wait on its writers forever.

    The writers are stopped with a large state queued, so the queue feeder thread is stuck on a full pipe.
    The mp-child case is the manual cluster, where the process exits without running atexit handlers.
    """
    script = f"""
import multiprocessing as mp, os, signal
from unittest.mock import MagicMock
import numpy as np
from anemoi.inference.outputs.parallel import ParallelOutput

def run():
    context, metadata = MagicMock(output_frequency=None), MagicMock(typed_variables={{}})
    output = ParallelOutput(context, metadata, output={{"printer": {{"path": {str(tmp_path / "out.txt")!r}}}}}, num_writers=2)
    output.open({{"fields": {{"a": np.zeros(1), "b": np.zeros(1)}}, "date": "2020-01-01"}})
    for process in output._processes:
        os.kill(process.pid, signal.SIGSTOP)
    output.write_state({{"fields": {{"a": np.zeros(500_000), "b": np.zeros(500_000)}}, "date": "2020-01-01"}})
    raise RuntimeError("failure before close")

if {in_child}:
    child = mp.get_context("fork").Process(target=run)
    child.start()
    child.join()
    raise SystemExit(child.exitcode)
run()
"""
    proc = subprocess.Popen([sys.executable, "-c", script], stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        _, stderr = proc.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)  # also the stopped writers, so a failure leaves nothing behind
        raise
    assert proc.returncode == 1
    assert "failure before close" in stderr


class TestParallelOutputChunkStrategy:
    def _make(self, **kwargs):
        context, metadata = _make_context_and_metadata(kwargs.pop("typed_variables", None))
        kwargs.setdefault("output", {"recording": {"path": "out.json"}})
        return ParallelOutput(context, metadata, **kwargs)

    def test_default_strategy_is_by_worker(self):
        po = self._make(num_writers=2)
        # by_worker yields exactly one chunk per writer
        chunks = list(po.chunking_func(_make_state(6)))
        assert len(chunks) == po.num_writers

    def test_valid_strategies_constant(self):
        assert set(VALID_CHUNK_STRATEGIES) == {"by_worker", "by_metadata", "by_size"}

    def test_by_worker_string(self):
        po = self._make(num_writers=3, chunk_strategy="by_worker")
        assert len(list(po.chunking_func(_make_state(6)))) == 3

    def test_by_size_dict(self):
        po = self._make(num_writers=2, chunk_strategy={"by_size": {"fields_per_chunk": 2}})
        sizes = [len(c["fields"]) for c in po.chunking_func(_make_state(6))]
        assert sizes == [2, 2, 2]

    def test_by_metadata_dict(self):
        typed = _make_typed_variables(4, levtype=["sfc", "sfc", "pl", "pl"])
        po = self._make(
            num_writers=2,
            typed_variables=typed,
            chunk_strategy={"by_metadata": {"keys": ["levtype"]}},
        )
        sizes = sorted(len(c["fields"]) for c in po.chunking_func(_make_state(4)))
        assert sizes == [2, 2]

    def test_invalid_strategy_name_string_raises(self):
        with pytest.raises(ValueError, match="Invalid chunk_strategy"):
            self._make(chunk_strategy="by_nonsense")

    def test_invalid_strategy_name_dict_raises(self):
        with pytest.raises(ValueError, match="Invalid chunk_strategy"):
            self._make(chunk_strategy={"by_nonsense": {}})

    def test_wrong_type_raises(self):
        with pytest.raises(ValueError, match="must be a string or a dictionary"):
            self._make(chunk_strategy=123)

    def test_dict_with_multiple_keys_raises(self):
        with pytest.raises(ValueError, match="exactly one key"):
            self._make(chunk_strategy={"by_size": {"fields_per_chunk": 2}, "by_worker": {}})

    def test_by_size_missing_param_raises(self):
        # by_size requires 'fields_per_chunk'
        with pytest.raises(TypeError):
            self._make(chunk_strategy={"by_size": {}})


# ── supports_parallel_output ──────────────────────────────────────────────────


class TestAddSuffixToPath:
    def test_plain_string(self):
        assert supports_parallel_output.add_suffix_to_path("output.grib", "_w0") == "output_w0.grib"

    def test_plain_path_object(self):
        assert supports_parallel_output.add_suffix_to_path(Path("output.grib"), "_w1") == "output_w1.grib"

    def test_nested_path(self):
        assert supports_parallel_output.add_suffix_to_path("/some/dir/forecast.nc", "_w2") == "/some/dir/forecast_w2.nc"

    def test_no_extension(self):
        assert supports_parallel_output.add_suffix_to_path("output", "_w0") == "output_w0"

    def test_url_s3(self):
        assert supports_parallel_output.add_suffix_to_path("s3://bucket/out.zarr", "_w3") == "s3://bucket/out_w3.zarr"

    def test_url_scheme_preserved(self):
        result = supports_parallel_output.add_suffix_to_path("s3://bucket/out.zarr", "_w0")
        assert result.startswith("s3://bucket/")

    def test_non_path_store_returns_unchanged(self):
        store = object()
        assert supports_parallel_output.add_suffix_to_path(store, "_w0") is store

    def test_non_path_store_logs_warning(self, caplog):
        import logging

        with caplog.at_level(logging.WARNING):
            supports_parallel_output.add_suffix_to_path(object(), "_w0")
        assert "cannot apply suffix" in caplog.text


class TestSupportsParallelOutputDecorator:
    def _make_cls(self, *args):
        @supports_parallel_output(*args)
        class _Output:
            def __init__(self, *, path=None, archive_requests=None, **kwargs):
                self.path = path
                self.archive_requests = archive_requests

        return _Output

    def test_suffix_applied(self):
        obj = self._make_cls("path")(path="out.grib", **{"_parallel-output-suffix": "_w0"})
        assert obj.path == "out_w0.grib"

    def test_no_suffix_unchanged(self):
        obj = self._make_cls("path")(path="out.grib")
        assert obj.path == "out.grib"

    def test_suffix_consumed_not_forwarded(self):
        @supports_parallel_output("path")
        class _O:
            def __init__(self, c, m, *, path=None, **kw):
                self.kw = kw

        obj = _O("c", "m", path="out.grib", **{"_parallel-output-suffix": "_w0"})
        assert "_parallel-output-suffix" not in obj.kw

    def test_none_path_not_modified(self):
        obj = self._make_cls("path")(path=None, **{"_parallel-output-suffix": "_w0"})
        assert obj.path is None

    def test_invalid_suffix_type_raises(self):
        with pytest.raises(ValueError, match="_parallel-output-suffix"):
            self._make_cls("path")(path="out.grib", **{"_parallel-output-suffix": 42})

    def test_marks_class_attribute(self):
        @supports_parallel_output("path")
        class _O:
            def __init__(self, *a, **kw):
                pass

        assert getattr(_O, "_supports_parallel_output", False)

    def test_nested_suffix_applied(self):
        obj = self._make_cls("archive_requests.path")(
            archive_requests={"path": "out.json"}, **{"_parallel-output-suffix": "_w0"}
        )
        assert obj.archive_requests["path"] == "out_w0.json"

    def test_multiple_args_applied(self):
        obj = self._make_cls("path", "archive_requests.path")(
            path="out.grib",
            archive_requests={"path": "out.json"},
            **{"_parallel-output-suffix": "_w0"},
        )
        assert obj.path == "out_w0.grib"
        assert obj.archive_requests["path"] == "out_w0.json"

    def test_deep_nested_suffix_applied(self):
        obj = self._make_cls("archive_requests.sub.path")(
            archive_requests={"sub": {"path": "out.json"}},
            **{"_parallel-output-suffix": "_w0"},
        )
        assert obj.archive_requests["sub"]["path"] == "out_w0.json"

    def test_nested_no_suffix_unchanged(self):
        obj = self._make_cls("archive_requests.path")(archive_requests={"path": "out.json"})
        assert obj.archive_requests["path"] == "out.json"

    def test_nested_missing_leaf_key_ignored(self):
        obj = self._make_cls("archive_requests.path")(
            archive_requests={"other": "value"}, **{"_parallel-output-suffix": "_w0"}
        )
        assert obj.archive_requests == {"other": "value"}

    def test_nested_missing_parent_key_ignored(self):
        obj = self._make_cls("archive_requests.path")(**{"_parallel-output-suffix": "_w0"})
        assert obj.archive_requests is None

    def test_nested_parent_not_dict_ignored(self):
        obj = self._make_cls("archive_requests.path")(
            archive_requests="not-a-dict", **{"_parallel-output-suffix": "_w0"}
        )
        assert obj.archive_requests == "not-a-dict"

    def test_nested_leaf_none_not_modified(self):
        obj = self._make_cls("archive_requests.path")(
            archive_requests={"path": None}, **{"_parallel-output-suffix": "_w0"}
        )
        assert obj.archive_requests["path"] is None
