# Copyright (c) QuantCo 2025-2026
# SPDX-License-Identifier: BSD-3-Clause

import datetime as dt
import decimal
import math
from typing import Any, cast
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from polars._typing import TimeUnit

import dataframely as dy
from dataframely.columns.float import _BaseFloat
from dataframely.random import Generator
from dataframely.testing import (
    COLUMN_TYPES,
    INTEGER_COLUMN_TYPES,
    SUPERTYPE_COLUMN_TYPES,
)
from dataframely.testing.factory import create_schema


@pytest.fixture()
def generator() -> Generator:
    return Generator(seed=42)


@pytest.mark.parametrize("column_type", COLUMN_TYPES + SUPERTYPE_COLUMN_TYPES)
def test_sample_custom_check(
    column_type: type[dy.Column], generator: Generator
) -> None:
    column = column_type(check=lambda expr: expr)
    with pytest.raises(ValueError):
        column.sample(generator)


@pytest.mark.parametrize("column_type", COLUMN_TYPES + SUPERTYPE_COLUMN_TYPES)
@pytest.mark.parametrize("nullable", [True, False])
def test_sample_valid(
    column_type: type[dy.Column], nullable: bool, generator: Generator
) -> None:
    if issubclass(column_type, _BaseFloat):
        # let's avoid sampling NaN and Inf by setting min/max
        column: dy.Column = column_type(nullable=nullable, min=-10_000, max=10_000)
    else:
        column = column_type(nullable=nullable)
    samples = sample_and_validate(column, generator, n=10_000)
    if nullable:
        assert math.isclose(cast(float, samples.is_null().mean()), 0.1, abs_tol=0.01)


def test_sample_any(generator: Generator) -> None:
    column = dy.Any()
    samples = sample_and_validate(column, generator, n=100)
    assert samples.is_null().all()


@pytest.mark.parametrize("column_type", INTEGER_COLUMN_TYPES)
@pytest.mark.parametrize("min_kwargs", [{}, {"min": 10}, {"min_exclusive": 10}])
@pytest.mark.parametrize("max_kwargs", [{}, {"max": 100}, {"max_exclusive": 100}])
def test_sample_integer_min_max(
    column_type: type[dy.Column],
    min_kwargs: dict[str, Any],
    max_kwargs: dict[str, Any],
    generator: Generator,
) -> None:
    column = column_type(**min_kwargs, **max_kwargs)
    samples = sample_and_validate(column, generator, n=10_000)
    if min_kwargs and max_kwargs:
        assert samples.min() == (
            min_kwargs["min"]
            if "min" in min_kwargs
            else min_kwargs["min_exclusive"] + 1
        )
        assert samples.max() == (
            max_kwargs["max"]
            if "max" in max_kwargs
            else max_kwargs["max_exclusive"] - 1
        )


@pytest.mark.parametrize("column_type", INTEGER_COLUMN_TYPES)
def test_sample_integer_is_in(
    column_type: type[dy.Column], generator: Generator
) -> None:
    column = column_type(is_in=[4, 5, 6])  # type: ignore
    samples = sample_and_validate(column, generator, n=10_000)
    assert math.isclose(samples.mean(), 5, abs_tol=0.1)  # type: ignore
    assert samples.min() == 4
    assert samples.max() == 6


@pytest.mark.parametrize(
    "column",
    [
        dy.String(regex=".*", min_length=1),
        dy.String(regex=".*", max_length=2),
        dy.String(regex=".*", min_length=1, max_length=5),
    ],
)
def test_sample_string_invalid(column: dy.Column, generator: Generator) -> None:
    with pytest.raises(ValueError):
        column.sample(generator)


@pytest.mark.parametrize(
    "column",
    [
        dy.String(),
        dy.String(min_length=3),
        dy.String(max_length=5),
        dy.String(min_length=3, max_length=5),
        dy.String(regex="[abc]def(ghi)?"),
    ],
)
def test_sample_string(column: dy.Column, generator: Generator) -> None:
    sample_and_validate(column, generator, n=10_000)


def test_sample_decimal(generator: Generator) -> None:
    column = dy.Decimal(precision=3, scale=2, max_exclusive=decimal.Decimal("6.5"))
    samples = sample_and_validate(column, generator, n=100_000)
    assert samples.min() == decimal.Decimal("-9.99")
    assert samples.max() == decimal.Decimal("6.49")


def test_sample_date(generator: Generator) -> None:
    column = dy.Date(
        min=dt.date(2020, 1, 1), max=dt.date(2021, 12, 1), resolution="1mo"
    )
    samples = sample_and_validate(column, generator, n=100_000)
    assert samples.min() == dt.date(2020, 1, 1)
    assert samples.max() == dt.date(2021, 12, 1)


def test_sample_date_9999(generator: Generator) -> None:
    column = dy.Date(
        min=dt.date(9998, 1, 1), max=dt.date(9999, 12, 1), resolution="1mo"
    )
    samples = sample_and_validate(column, generator, n=100_000)
    assert samples.min() == dt.date(9998, 1, 1)
    assert samples.max() == dt.date(9999, 12, 1)


def test_sample_datetime(generator: Generator) -> None:
    column = dy.Datetime(
        min=dt.datetime(2020, 1, 1),
        max_exclusive=dt.datetime(2022, 1, 1),
        resolution="1d",
    )
    samples = sample_and_validate(column, generator, n=100_000)
    assert samples.min() == dt.datetime(2020, 1, 1)
    assert samples.max() == dt.datetime(2021, 12, 31)


def test_sample_datetime_time_zone(generator: Generator) -> None:
    # Arrange
    berlin = ZoneInfo("Europe/Berlin")
    column = dy.Datetime(
        min=dt.datetime(2020, 1, 1, tzinfo=berlin),
        max_exclusive=dt.datetime(2020, 1, 1, 1, tzinfo=berlin),
        resolution="1m",
        time_zone="Europe/Berlin",
    )

    # Act
    samples = sample_and_validate(column, generator, n=10_000)

    # Assert
    assert samples.min() == dt.datetime(2020, 1, 1, tzinfo=berlin)
    assert samples.max() == dt.datetime(2020, 1, 1, 0, 59, tzinfo=berlin)


def test_sample_time(generator: Generator) -> None:
    column = dy.Time(min=dt.time(), max=dt.time(23, 59), resolution="1m")
    samples = sample_and_validate(column, generator, n=1_000_000)
    assert samples.min() == dt.time()
    assert samples.max() == dt.time(23, 59)


def test_sample_duration(generator: Generator) -> None:
    column = dy.Duration(
        min=dt.timedelta(hours=24), max=dt.timedelta(hours=120), resolution="12h"
    )
    samples = sample_and_validate(column, generator, n=100_000)
    assert samples.min() == dt.timedelta(hours=24)
    assert samples.max() == dt.timedelta(hours=120)


def test_sample_enum(generator: Generator) -> None:
    column = dy.Enum(["a", "b", "c"], nullable=False)
    samples = sample_and_validate(column, generator, n=10_000)
    assert set(samples) == {"a", "b", "c"}


@pytest.mark.parametrize("physical", [pl.UInt8, pl.UInt16, pl.UInt32])
@pytest.mark.parametrize("explicit_categories", [False, True])
@pytest.mark.parametrize("nullable", [False, True])
@pytest.mark.parametrize("n", [0, 10_000])
def test_sample_categorical(
    physical: type[pl.DataType],
    explicit_categories: bool,
    nullable: bool,
    n: int,
    generator: Generator,
) -> None:
    categories = (
        pl.Categories("sample", physical=physical) if explicit_categories else physical
    )
    schema = create_schema("test", {"a": dy.Categorical(categories, nullable=nullable)})
    column = schema.columns()["a"]
    samples = sample_and_validate(column, generator, n=n)
    assert len(samples) == n
    assert samples.dtype == column.dtype
    assert samples.to_physical().dtype == physical
    assert samples.drop_nulls().n_unique() <= (256 if physical == pl.UInt8 else 702)
    if n:
        assert samples.is_null().any() == nullable


def test_sample_list(generator: Generator) -> None:
    column = dy.List(
        dy.String(regex="[abc]"), nullable=True, min_length=5, max_length=10
    )
    samples = sample_and_validate(column, generator, n=10_000)
    assert set(samples.list.len()) == set(range(5, 11)) | {None}


def test_sample_array(generator: Generator) -> None:
    column = dy.Array(dy.Bool(nullable=True), (2, 3), nullable=True)
    samples = sample_and_validate(column, generator, n=10_000)
    assert samples.is_null().any()
    assert set(samples.arr.len()) == {2, None}


def test_sample_struct(generator: Generator) -> None:
    column = dy.Struct(
        {"a": dy.String(regex="[abc]"), "b": dy.String(regex="[a-z]xx")}, nullable=True
    )
    samples = sample_and_validate(column, generator, n=10_000)
    assert samples.is_null().any()
    assert len(samples) == 10_000


@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
@pytest.mark.parametrize("resolution", [None, "1h"])
def test_sample_datetime_time_unit(
    generator: Generator, time_unit: TimeUnit, resolution: str | None
) -> None:
    column = dy.Datetime(
        min=dt.datetime(2020, 1, 1),
        max_exclusive=dt.datetime(2022, 1, 1),
        resolution=resolution,
        time_unit=time_unit,
    )
    samples = sample_and_validate(column, generator, n=10_000)
    assert samples.dtype == column.dtype
    assert set(samples.dt.year()) == {2020, 2021}


@pytest.mark.parametrize(
    ("time_unit", "min_year", "max_year"),
    [("ms", 1, 9999), ("us", 1, 9999), ("ns", 1678, 2262)],
)
@pytest.mark.parametrize("time_zone", [None, "America/New_York", "Asia/Tokyo"])
@pytest.mark.parametrize("resolution", [None, "1y"])
def test_sample_datetime_time_unit_default_bounds(
    generator: Generator,
    time_unit: TimeUnit,
    min_year: int,
    max_year: int,
    time_zone: str | None,
    resolution: str | None,
) -> None:
    column = dy.Datetime(
        time_unit=time_unit, time_zone=time_zone, resolution=resolution
    )
    samples = sample_and_validate(column, generator, n=10_000)
    assert samples.dtype == column.dtype
    years = samples.dt.year().to_list()
    assert min_year <= min(years) <= min_year + 10
    assert max_year - 10 <= max(years) <= max_year


@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
@pytest.mark.parametrize("resolution", [None, "1h"])
def test_sample_duration_time_unit(
    generator: Generator, time_unit: TimeUnit, resolution: str | None
) -> None:
    column = dy.Duration(
        min=dt.timedelta(days=1),
        max=dt.timedelta(days=5),
        resolution=resolution,
        time_unit=time_unit,
    )
    samples = sample_and_validate(column, generator, n=10_000)
    assert samples.dtype == column.dtype
    assert set(samples.dt.total_days()) >= {1, 2, 3, 4}


@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
def test_sample_duration_time_unit_exclusive_bounds(
    generator: Generator, time_unit: TimeUnit
) -> None:
    column = dy.Duration(
        min_exclusive=dt.timedelta(milliseconds=-10),
        max_exclusive=dt.timedelta(milliseconds=-5),
        time_unit=time_unit,
    )
    sample_and_validate(column, generator, n=10_000)


@pytest.mark.parametrize("resolution", [None, "1d"])
def test_sample_duration_nanoseconds_range(
    generator: Generator, resolution: str | None
) -> None:
    # 300 years do not fit into 64-bit nanoseconds
    bound = dt.timedelta(days=300 * 365)
    column = dy.Duration(min=-bound, max=bound, resolution=resolution, time_unit="ns")
    samples = sample_and_validate(column, generator, n=10_000)
    days = samples.dt.total_days().to_list()
    assert min(days) < -100_000
    assert max(days) > 100_000


@pytest.mark.parametrize(
    "column",
    [
        dy.Datetime(
            min=dt.datetime(2262, 4, 11, 23, 47, 16, 854_775),
            max=dt.datetime(2262, 4, 11, 23, 47, 16, 854_775),
            time_unit="ns",
        ),
        dy.Datetime(
            min=dt.datetime(2262, 4, 11, tzinfo=ZoneInfo("America/Bogota")),
            max=dt.datetime(2262, 4, 11, tzinfo=ZoneInfo("America/Bogota")),
            time_zone="America/Bogota",
            time_unit="ns",
        ),
        dy.Duration(
            min=dt.timedelta(days=106_000),
            max=dt.timedelta(days=106_000),
            time_unit="ns",
        ),
    ],
)
def test_sample_nanoseconds_single_value_at_limit(
    generator: Generator, column: dy.Column
) -> None:
    samples = sample_and_validate(column, generator, n=10)
    assert samples.n_unique() == 1


# --------------------------------------- UTILS -------------------------------------- #


def sample_and_validate(
    column: dy.Column, generator: Generator, *, n: int
) -> pl.Series:
    samples = column.sample(generator, n=n)
    schema = create_schema("test", {"a": column})
    schema.validate(pl.DataFrame({"a": samples}))
    return samples
