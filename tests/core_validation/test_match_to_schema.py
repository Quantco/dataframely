# Copyright (c) QuantCo 2025-2026
# SPDX-License-Identifier: BSD-3-Clause

import datetime as dt
from typing import Literal

import polars as pl
import pytest

import dataframely as dy
from dataframely._base_schema import ORIGINAL_COLUMN_PREFIX
from dataframely._match_to_schema import _cast_if_required, match_to_schema
from dataframely.exc import SchemaError
from dataframely.testing import create_schema


@pytest.mark.parametrize("casting", ["none", "lenient", "strict"])
def test_missing_columns(casting: Literal["none", "lenient", "strict"]) -> None:
    schema = create_schema("test", {"a": dy.Int64(), "b": dy.String()})
    lf = pl.LazyFrame({"a": [1, 2, 3]})
    with pytest.raises(SchemaError, match=r"1 missing columns for schema 'test'"):
        match_to_schema(lf, schema, casting=casting).collect()


def test_invalid_dtype() -> None:
    schema = create_schema("test", {"a": dy.Int64(), "b": dy.String()})
    lf = pl.LazyFrame({"a": [1, 2, 3], "b": [1, 2, 3]})
    with pytest.raises(
        SchemaError, match=r"1 columns with invalid dtype for schema 'test'"
    ):
        match_to_schema(lf, schema, casting="none").collect()


@pytest.mark.parametrize("casting", ["lenient", "strict"])
def test_cast_only_if_necessary(casting: Literal["none", "lenient", "strict"]) -> None:
    schema = create_schema(
        "test", {"a": dy.Integer(), "b": dy.Integer(), "c": dy.Integer()}
    )
    lf = pl.LazyFrame(
        {"a": [1, 2, 3], "b": [1, 2, 3], "c": ["1", "2", "3"]},
        schema={"a": pl.Int64, "b": pl.UInt8, "c": pl.String},
    )
    result = match_to_schema(lf, schema, casting=casting).collect()
    assert result.schema["a"] == pl.Int64
    assert result.schema["b"] == pl.UInt8
    assert result.schema["c"] == pl.Int64


def test_retain_original_columns() -> None:
    schema = create_schema("test", {"a": dy.Int64(), "b": dy.String()})
    lf = pl.LazyFrame({"a": [1, 2, 3], "b": ["1", "2", "3"]})
    result = match_to_schema(lf, schema, casting="lenient").collect()
    assert set(result.schema.names()) == {
        "a",
        "b",
        f"{ORIGINAL_COLUMN_PREFIX}a",
        f"{ORIGINAL_COLUMN_PREFIX}b",
    }


@pytest.mark.parametrize(
    ("dtype", "column", "expected"),
    [
        (pl.Int64(), dy.Int64(), pl.Int64()),
        (pl.Int64(), dy.Int32(), pl.Int32()),
        (pl.UInt8(), dy.Integer(), pl.UInt8()),
        (pl.UInt8(), dy.Float(), pl.Float64()),
        (pl.UInt8(), dy.Any(), pl.UInt8()),
    ],
)
def test_cast_if_required(
    dtype: pl.DataType, column: dy.Column, expected: pl.DataType
) -> None:
    expr = _cast_if_required(dtype.to_dtype_expr().default_value(), dtype, column)
    assert pl.select(expr).dtypes[0] == expected


@pytest.mark.parametrize(
    ("column", "values", "expected_dtype", "expected"),
    [
        (
            dy.Date(),
            ["2024-01-01", "2024-06-15"],
            pl.Date(),
            [dt.date(2024, 1, 1), dt.date(2024, 6, 15)],
        ),
        (
            dy.Datetime(),
            ["2024-01-01T10:00:00", "2024-06-15T23:59:59"],
            pl.Datetime("us"),
            [
                dt.datetime(2024, 1, 1, 10, 0, 0),
                dt.datetime(2024, 6, 15, 23, 59, 59),
            ],
        ),
        (
            dy.Datetime(time_unit="ms"),
            ["2024-01-01T10:00:00.123"],
            pl.Datetime("ms"),
            [dt.datetime(2024, 1, 1, 10, 0, 0, 123000)],
        ),
        (
            dy.Time(),
            ["10:00:00", "23:59:59"],
            pl.Time(),
            [dt.time(10, 0, 0), dt.time(23, 59, 59)],
        ),
    ],
)
def test_cast_string_to_temporal(
    column: dy.Column,
    values: list[str],
    expected_dtype: pl.DataType,
    expected: list[object],
) -> None:
    # Arrange
    schema = create_schema("test", {"a": column})
    lf = pl.LazyFrame({"a": values})

    # Act
    result = match_to_schema(lf, schema, casting="strict").collect()

    # Assert
    assert result.schema["a"] == expected_dtype
    assert result["a"].to_list() == expected


def test_cast_string_to_datetime_offset_aware() -> None:
    # Arrange
    schema = create_schema("test", {"a": dy.Datetime()})
    lf = pl.LazyFrame({"a": ["2024-01-01T10:00:00+00:00", "2024-01-01T10:00:00+02:00"]})

    # Act
    result = match_to_schema(lf, schema, casting="strict").collect()

    # Assert
    assert result.schema["a"] == pl.Datetime("us")
    assert result["a"].to_list() == [
        dt.datetime(2024, 1, 1, 10, 0, 0),
        dt.datetime(2024, 1, 1, 8, 0, 0),
    ]


def test_cast_string_to_date_invalid_value() -> None:
    # Arrange
    schema = create_schema("test", {"a": dy.Date()})
    lf = pl.LazyFrame({"a": ["2024-01-01", "not-a-date"]})

    # Act
    result = match_to_schema(lf, schema, casting="lenient").collect()

    # Assert
    with pytest.raises(pl.exceptions.InvalidOperationError):
        match_to_schema(lf, schema, casting="strict").collect()
    assert result["a"].to_list() == [dt.date(2024, 1, 1), None]
