# Copyright (c) QuantCo 2025-2026
# SPDX-License-Identifier: BSD-3-Clause

from typing import Annotated

import polars as pl
import pytest

import dataframely as dy


class MyTestSchema(dy.Schema):
    shared = dy.UInt8(primary_key=True)
    u = dy.UInt8()
    v = dy.UInt8()


class MyTestSchema2(dy.Schema):
    shared = dy.UInt8(primary_key=True)
    id = dy.UInt8(primary_key=True)
    x = dy.UInt8()
    y = dy.UInt8()


class MyTestCollection(dy.Collection):
    a: dy.LazyFrame[MyTestSchema]
    b: Annotated[
        dy.LazyFrame[MyTestSchema2],
        dy.CollectionMember(propagate_row_failures=True),
    ]

    @dy.filter()
    def x_greater_u(self) -> pl.LazyFrame:
        return (
            self.a.join(self.b, on="shared")
            .filter(pl.col("x") > pl.col("u"))
            .unique("shared")
        )


@pytest.fixture()
def valid_a() -> pl.LazyFrame:
    return pl.LazyFrame(
        [
            {"shared": 1, "u": 10, "v": 5},
            {"shared": 2, "u": 20, "v": 15},
            {"shared": 3, "u": 30, "v": 25},
        ]
    )


@pytest.fixture()
def valid_b() -> pl.LazyFrame:
    return pl.LazyFrame(
        [
            {"shared": 1, "id": 1, "x": 15, "y": 50},
            {"shared": 2, "id": 1, "x": 25, "y": 60},
            {"shared": 2, "id": 2, "x": 25, "y": 70},
            {"shared": 3, "id": 1, "x": 5, "y": 70},
        ]
    )


@pytest.fixture()
def invalid_b() -> pl.LazyFrame:
    return pl.LazyFrame(
        [
            {"shared": 1, "id": 1, "x": 15, "y": 50},
            {"shared": 2, "id": 1, "x": 25, "y": 60},
            {
                "shared": 2,
                "id": 2,
                "x": 25,
                "y": None,
            },  # invalid row, should be propagated
            {"shared": 3, "id": 1, "x": 10, "y": 70},  # filtered out due to the filter
        ]
    )


class IgnoredPropagatingCollection(dy.Collection):
    a: dy.LazyFrame[MyTestSchema]
    b: Annotated[
        dy.LazyFrame[MyTestSchema2],
        dy.CollectionMember(ignored_in_filters=True, propagate_row_failures=True),
    ]


def test_collection_propagate_row_failures_meta() -> None:
    assert MyTestCollection._failure_propagating_members() == {"b"}


def test_collection_propagate_row_failures_ignored_in_filters_meta() -> None:
    # `ignored_in_filters` disables propagation, so `b` must not be listed.
    assert IgnoredPropagatingCollection._failure_propagating_members() == set()


def test_collection_propagate_row_failures_ignored_in_filters(
    valid_a: pl.LazyFrame,
    invalid_b: pl.LazyFrame,
) -> None:
    # Arrange
    dfs = {
        "a": valid_a,
        "b": invalid_b,
    }

    # Act
    success, failures = IgnoredPropagatingCollection.filter(
        dfs,
        cast=True,
    )

    # Assert: An ignored member does not propagate its row failures, so `a` keeps all rows.
    assert success.a.select("shared").collect().to_series().to_list() == [1, 2, 3]
    assert "b|failure_propagation" not in failures["a"].counts()


def test_collection_propagate_row_failure_no_propagation(
    valid_a: pl.LazyFrame,
    valid_b: pl.LazyFrame,
) -> None:
    success, failures = MyTestCollection.filter(
        {
            "a": valid_a,
            "b": valid_b,
        },
        cast=True,
    )
    # Assert that only id 3 is filtered out (caused by the filter)
    assert success.a.select("shared").collect().to_series().to_list() == [1, 2]
    assert success.b.select("shared").collect().to_series().to_list() == [1, 2, 2]
    # Assert that nothing is filtered out due to propagation
    for member_name in MyTestCollection.members().keys():
        assert failures[member_name].counts()["x_greater_u"] == 1
        assert len(failures[member_name].counts()) == 1


def test_collection_propagate_row_failure_with_propagation(
    valid_a: pl.LazyFrame,
    invalid_b: pl.LazyFrame,
) -> None:
    success, failures = MyTestCollection.filter(
        {
            "a": valid_a,
            "b": invalid_b,
        },
        cast=True,
    )
    # Assert that id 2 is also filtered out
    assert success.a.select("shared").collect().to_series().to_list() == [1]
    assert success.b.select("shared").collect().to_series().to_list() == [1]
    # Assert that nothing is filtered out due to propagation
    for member_name in MyTestCollection.members().keys():
        assert failures[member_name].counts()["x_greater_u"] == 1
        assert failures[member_name].counts()["b|failure_propagation"] == 1
        assert failures[member_name].counts()["x_greater_u"] == 1
        assert failures[member_name].counts()["b|failure_propagation"] == 1
    assert len(failures["a"].counts()) == 2
    assert len(failures["b"].counts()) == 3


class OptionalPropagatingCollection(dy.Collection):
    a: dy.LazyFrame[MyTestSchema]
    b: Annotated[
        dy.LazyFrame[MyTestSchema2] | None,
        dy.CollectionMember(propagate_row_failures=True),
    ]


@pytest.mark.parametrize("lazy", [False, True])
def test_collection_propagate_row_failures_optional_member_missing(
    valid_a: pl.LazyFrame, lazy: bool
) -> None:
    # Act
    success, failures = OptionalPropagatingCollection.filter(
        {"a": valid_a}, cast=True, lazy=lazy
    ).collect_all()

    # Assert
    assert success.b is None
    assert success.a.select("shared").collect().to_series().to_list() == [1, 2, 3]
    assert failures.keys() == {"a"}
    assert len(failures["a"]) == 0


def test_collection_propagate_row_failures_optional_member_missing_validate(
    valid_a: pl.LazyFrame,
) -> None:
    validated = OptionalPropagatingCollection.validate({"a": valid_a}, cast=True)
    assert validated.b is None


@pytest.mark.parametrize("lazy", [False, True])
def test_collection_propagate_row_failures_cast_primary_key(
    valid_a: pl.LazyFrame, invalid_b: pl.LazyFrame, lazy: bool
) -> None:
    # Arrange: the last primary key of `b` cannot be cast
    b = pl.concat(
        [
            invalid_b.with_columns(pl.col("shared").cast(pl.String)),
            pl.LazyFrame([{"shared": "invalid", "id": 1, "x": 1, "y": 1}]),
        ]
    )

    # Act
    success, failures = OptionalPropagatingCollection.filter(
        {"a": valid_a, "b": b}, cast=True, lazy=lazy
    ).collect_all()

    # Assert
    assert success.a.select("shared").collect().to_series().to_list() == [1, 3]
    assert success.b is not None
    assert success.b.select("shared").collect().to_series().to_list() == [1, 3]
    assert failures["a"].counts() == {"b|failure_propagation": 1}
    assert failures["b"].counts() == {
        "b|failure_propagation": 1,
        "y|nullability": 1,
        "shared|dtype": 1,
    }
    # The failure info still contains the original primary keys
    assert set(failures["b"].invalid()["shared"]) == {"2", "invalid"}
