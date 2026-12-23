# Copyright (c) QuantCo 2025-2026
# SPDX-License-Identifier: BSD-3-Clause

from typing import Any

import polars as pl
import pytest

import dataframely as dy
from dataframely.columns._base import Column
from dataframely.testing import create_schema, validation_mask


@pytest.mark.parametrize(
    "inner",
    [
        (dy.Int64(nullable=True)),
        (dy.Integer(nullable=True)),
    ],
)
def test_integer_array(inner: Column) -> None:
    schema = create_schema("test", {"a": dy.Array(inner, 1)})
    assert schema.is_valid(
        pl.DataFrame(
            {"a": [[1], [2], [3]]},
            schema={
                "a": pl.Array(pl.Int64, 1),
            },
        )
    )


def test_invalid_inner_type() -> None:
    schema = create_schema("test", {"a": dy.Array(dy.Int64(nullable=True), 1)})
    assert not schema.is_valid(pl.DataFrame({"a": [["1"], ["2"], ["3"]]}))


def test_invalid_shape() -> None:
    schema = create_schema("test", {"a": dy.Array(dy.Int64(nullable=True), 2)})
    assert not schema.is_valid(
        pl.DataFrame(
            {"a": [[1], [2], [3]]},
            schema={
                "a": pl.Array(pl.Int64, 1),
            },
        )
    )


@pytest.mark.parametrize(
    ("column", "dtype", "is_valid"),
    [
        (
            dy.Array(dy.Int64(nullable=True), 1),
            pl.Array(pl.Int64(), 1),
            True,
        ),
        (
            dy.Array(dy.String(nullable=True), 1),
            pl.Array(pl.Int64(), 1),
            False,
        ),
        (
            dy.Array(dy.String(nullable=True), 1),
            pl.Array(pl.Int64(), 2),
            False,
        ),
        (
            dy.Array(dy.Int64(nullable=True), (1,)),
            pl.Array(pl.Int64(), (1,)),
            True,
        ),
        (
            dy.Array(dy.Int64(nullable=True), (1,)),
            pl.Array(pl.Int64(), (2,)),
            False,
        ),
        (
            dy.Array(dy.String(nullable=True), 1),
            dy.Array(dy.String(nullable=True), 1),
            False,
        ),
        (
            dy.Array(dy.String(nullable=True), 1),
            dy.String(),
            False,
        ),
        (
            dy.Array(dy.String(nullable=True), 1),
            pl.String(),
            False,
        ),
        (
            dy.Array(dy.Array(dy.String(nullable=True), 1), 1),
            pl.Array(pl.String(), (1, 1)),
            True,
        ),
        (
            dy.Array(dy.String(nullable=True), (1, 1)),
            pl.Array(pl.Array(pl.String(), 1), 1),
            True,
        ),
        (dy.Array(dy.Integer(), 2), pl.Array(pl.Int32(), 2), True),
        (dy.Array(dy.Integer(), 2), pl.Array(pl.UInt8(), 2), True),
        (dy.Array(dy.Float(), 2), pl.Array(pl.Float32(), 2), True),
        (dy.Array(dy.Float(), 2), pl.Array(pl.Float32(), 3), False),
        (dy.Array(dy.Float(), 2), pl.Array(pl.Int64(), 2), False),
        (dy.Array(dy.Decimal(scale=2), 2), pl.Array(pl.Decimal(10, 2), 2), True),
        (dy.Array(dy.Any(), 2), pl.Array(pl.Int8(), 2), True),
        (dy.Array(dy.List(dy.Integer()), 2), pl.Array(pl.List(pl.Int32()), 2), True),
        (dy.Array(dy.Integer(), (2, 3)), pl.Array(pl.Int32(), (2, 3)), True),
        (dy.Array(dy.Integer(), (2, 3)), pl.Array(pl.Int32(), (3, 2)), False),
        (dy.Array(dy.Integer(), (2, 3)), pl.Array(pl.Int32(), 2), False),
        (dy.Array(dy.Integer(), 2), pl.Array(pl.Int32(), (2, 3)), False),
        (dy.Array(dy.Array(dy.Integer(), 3), 2), pl.Array(pl.Int32(), (2, 3)), True),
        (
            dy.Array(dy.Struct({"a": dy.Integer()}), 2),
            pl.Array(pl.Struct({"a": pl.Int32()}), 2),
            True,
        ),
    ],
)
def test_validate_dtype(column: Column, dtype: pl.DataType, is_valid: bool) -> None:
    assert column.validate_dtype(dtype) == is_valid


@pytest.mark.parametrize("cast", [False, True])
@pytest.mark.parametrize(
    ("inner", "dtype"), [(dy.Integer(), pl.Int32()), (dy.Float(), pl.Float32())]
)
def test_validate_keeps_inner_dtype(
    inner: Column, dtype: pl.DataType, cast: bool
) -> None:
    schema = create_schema("test", {"a": dy.Array(inner, 2)})
    df = pl.DataFrame({"a": [[1, 2]]}, schema={"a": pl.Array(dtype, 2)})
    assert schema.validate(df, cast=cast).schema == df.schema


def test_nested_arrays() -> None:
    schema = create_schema(
        "test", {"a": dy.Array(dy.Array(dy.Int64(nullable=True), 1), 1)}
    )
    assert schema.is_valid(
        pl.DataFrame(
            {"a": [[[1]], [[2]], [[3]]]},
            schema={
                "a": pl.Array(pl.Int64, (1, 1)),
            },
        )
    )


def test_nested_array() -> None:
    schema = create_schema(
        "test", {"a": dy.Array(dy.Array(dy.Int64(nullable=True), 1), 1)}
    )
    assert schema.is_valid(
        pl.DataFrame(
            {"a": [[[1]], [[2]], [[3]]]},
            schema={
                "a": pl.Array(pl.Int64, (1, 1)),
            },
        )
    )


def test_array_with_rules() -> None:
    schema = create_schema(
        "test", {"a": dy.Array(dy.String(min_length=2, nullable=False), 1)}
    )
    df = pl.DataFrame(
        {"a": [["ab"], ["a"], [None]]},
        schema={"a": pl.Array(pl.String, 1)},
    )
    _, failures = schema.filter(df)
    assert validation_mask(df, failures).to_list() == [True, False, False]
    assert failures.counts() == {"a|inner_nullability": 1, "a|inner_min_length": 1}


@pytest.mark.parametrize(
    ("column", "prefix"),
    [
        (
            dy.Array(dy.String(min_length=2, nullable=False), (2, 2), nullable=True),
            "inner",
        ),
        # A multi-dimensional array must behave like the equivalent nested arrays
        (
            dy.Array(
                dy.Array(dy.String(min_length=2, nullable=False), 2), 2, nullable=True
            ),
            "inner_inner",
        ),
    ],
)
def test_multidimensional_array_with_rules(column: Column, prefix: str) -> None:
    # Arrange
    schema = create_schema("test", {"a": column})
    df = pl.DataFrame(
        {
            "a": [
                [["ab", "cd"], ["ef", "gh"]],
                [["ab", "c"], ["ef", "gh"]],
                [["ab", "cd"], [None, "gh"]],
                None,
            ]
        },
        schema={"a": pl.Array(pl.String, (2, 2))},
    )

    # Act
    _, failures = schema.filter(df)

    # Assert
    assert validation_mask(df, failures).to_list() == [True, False, False, True]
    assert failures.counts() == {
        f"a|{prefix}_nullability": 1,
        f"a|{prefix}_min_length": 1,
    }


@pytest.mark.parametrize(
    ("shape", "data"),
    [
        ((2, 3), [[[0, 1, 2], [3, 4, 5]], [[0, 1, 2], [3, -4, 5]]]),
        # Three dimensions wrap the inner rule twice.
        (
            (2, 2, 2),
            [
                [[[0, 1], [2, 3]], [[4, 5], [6, 7]]],
                [[[0, 1], [2, 3]], [[4, 5], [6, -7]]],
            ],
        ),
    ],
)
def test_multidimensional_array_with_numeric_rules(
    shape: tuple[int, ...], data: list[Any]
) -> None:
    # Arrange
    schema = create_schema("test", {"a": dy.Array(dy.Int64(min=0), shape)})
    df = pl.DataFrame({"a": data}, schema={"a": pl.Array(pl.Int64, shape)})

    # Act
    _, failures = schema.filter(df)

    # Assert
    assert validation_mask(df, failures).to_list() == [True, False]
    assert failures.counts() == {"a|inner_min": 1}


def test_array_with_pk() -> None:
    schema = create_schema(
        "test",
        {"a": dy.Array(dy.String(), 2, nullable=False, primary_key=True)},
    )
    df = pl.DataFrame(
        {"a": [["ab", "cd"], ["ef", "gh"], ["ab", "cd"]]},
        schema={"a": pl.Array(pl.String, 2)},
    )
    _, failures = schema.filter(df)
    assert validation_mask(df, failures).to_list() == [False, True, False]
    assert failures.counts() == {"primary_key": 2}


def test_array_with_primary_key_rule() -> None:
    schema = create_schema(
        "test", {"a": dy.Array(dy.String(min_length=2, primary_key=True), 2)}
    )
    df = pl.DataFrame(
        {"a": [["ab", "ab"], ["cd", "de"], ["def", "ghi"]]},
        schema={"a": pl.Array(pl.String, 2)},
    )
    _, failures = schema.filter(df)
    assert validation_mask(df, failures).to_list() == [False, True, True]
    assert failures.counts() == {"a|primary_key": 1}


def test_outer_nullability() -> None:
    schema = create_schema(
        "test",
        {"nullable": dy.Array(inner=dy.Integer(nullable=True), shape=1, nullable=True)},
    )
    df = pl.DataFrame({"nullable": [None, None]})
    schema.validate(df, cast=True)


def test_unique() -> None:
    schema = create_schema("test", {"a": dy.Array(dy.Integer(), shape=2, unique=True)})
    df = pl.DataFrame(
        {"a": [[1, 1], [1, 2], [1, 1], [1, 3]]}, schema={"a": pl.Array(pl.Int64, 2)}
    )
    _, failure = schema.filter(df)
    assert failure.counts() == {"a|unique": 2}
    assert validation_mask(df, failure).to_list() == [False, True, False, True]


def test_inner_unique() -> None:
    schema = create_schema("test", {"a": dy.Array(dy.Integer(unique=True), shape=2)})
    df = pl.DataFrame(
        {"a": [[1, 2], [1, 1], [2, 2], [1, 4]]}, schema={"a": pl.Array(pl.Int64, 2)}
    )
    _, failure = schema.filter(df)
    assert failure.counts() == {"a|inner_unique": 2}
    assert validation_mask(df, failure).to_list() == [True, False, False, True]
