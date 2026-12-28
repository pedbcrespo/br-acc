from __future__ import annotations

import ast
import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from bracc_etl.base import Pipeline

_MISSING = object()


def _load_keys(method: Any) -> set[str]:
    """Read direct string subscripts used by a pipeline's load method."""
    try:
        tree = ast.parse(inspect.getsource(method))
    except (OSError, TypeError, IndentationError, SyntaxError):
        return set()
    keys = {
        node.slice.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    }
    keys.update(
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    )
    return keys


def _materialize(value: Any) -> Any:
    if isinstance(value, pd.io.parsers.TextFileReader):
        try:
            chunks = list(value)
        finally:
            value.close()
        return pd.concat(chunks, ignore_index=False) if chunks else pd.DataFrame()
    if isinstance(value, Mapping):
        return {key: _materialize(item) for key, item in value.items()}
    return value


def _raw_input(pipeline: Pipeline) -> Any:
    extracted = getattr(pipeline, "_test_extracted", _MISSING)
    raw_fields = {
        name[1:]: _materialize(value)
        for name, value in vars(pipeline).items()
        if name.startswith("_raw_")
    }
    if isinstance(extracted, Mapping):
        data = dict(extracted)
        data.update(raw_fields)
        return data
    if raw_fields:
        if len(raw_fields) == 1:
            key, value = next(iter(raw_fields.items()))
            if key in {"raw_records", "raw_acts", "raw_entries", "raw_rows"}:
                return value
        return raw_fields
    if "_raw" in vars(pipeline):
        return pipeline._raw
    return extracted


@pytest.fixture(autouse=True)
def adapt_legacy_pipeline_tests(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """Keep existing transformation assertions while migrating off stateful ETL calls.

    Older pipeline tests populate ``_raw`` and call ``transform()``/``load()``
    without arguments. This test-only bridge feeds that fixture data through
    the current return-value API. The base lifecycle tests call the new API
    directly and do not use this bridge.
    """
    for candidate in vars(request.module).values():
        if (
            not inspect.isclass(candidate)
            or not issubclass(candidate, Pipeline)
            or candidate is Pipeline
            or not candidate.__module__.startswith("bracc_etl.pipelines.")
        ):
            continue

        original_extract = candidate.extract
        original_transform = candidate.transform
        original_load = candidate.load

        def extract(self: Pipeline, *args: Any, _method=original_extract, **kwargs: Any) -> Any:
            result = _materialize(_method(self, *args, **kwargs))
            self._test_extracted = result
            if isinstance(result, Mapping):
                for key, value in result.items():
                    if key.startswith("raw_"):
                        setattr(self, f"_{key}", value)
            elif result is not None:
                self._raw = result
            return result

        def transform(
            self: Pipeline,
            data: Any = _MISSING,
            _method=original_transform,
            **kwargs: Any,
        ) -> Any:
            if data is _MISSING:
                data = _raw_input(self)
                if isinstance(data, pd.DataFrame):
                    params = list(inspect.signature(_method).parameters.values())
                    annotation = str(params[1].annotation) if len(params) > 1 else ""
                    if annotation.startswith("tuple[") and "DataFrame" in annotation:
                        data = (data, 0)
                if (
                    isinstance(data, list)
                    and data
                    and isinstance(data[0], tuple)
                    and len(data[0]) == 2
                    and isinstance(data[0][1], Path)
                ):
                    chunks = self.iter_extract()
                    merged: dict[str, list[Any]] = {}
                    for chunk in chunks:
                        partial = _method(self, chunk, **kwargs)
                        for key, rows in partial.items():
                            merged.setdefault(key, []).extend(rows)
                    result = merged
                    self._test_transformed = result
                    for key, value in result.items():
                        setattr(self, key, value)
                    return result
            result = _method(self, data, **kwargs)
            self._test_transformed = result
            if isinstance(result, Mapping):
                for key, value in result.items():
                    setattr(self, key, value)
            return result

        def load(
            self: Pipeline,
            data: Any = _MISSING,
            _method=original_load,
            _keys=_load_keys(original_load),
            **kwargs: Any,
        ) -> Any:
            if data is _MISSING:
                data = getattr(self, "_test_transformed", _MISSING)
                if isinstance(data, Mapping):
                    data = {
                        key: getattr(self, key, value)
                        for key, value in data.items()
                    }
                elif data is _MISSING:
                    data = {key: getattr(self, key, []) for key in _keys}
            return _method(self, data, **kwargs)

        monkeypatch.setattr(candidate, "extract", extract)
        monkeypatch.setattr(candidate, "transform", transform)
        monkeypatch.setattr(candidate, "load", load)
