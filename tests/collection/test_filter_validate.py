# Copyright (c) QuantCo 2025-2026
# SPDX-License-Identifier: BSD-3-Clause

import polars as pl
import polars.exceptions as plexc
import pytest
from polars.testing import assert_frame_equal

import dataframely as dy
from dataframely.exc import ValidationError

# ------------------------------------------------------------------------------------ #
#                                        SCHEMA                                        #
# ------------------------------------------------------------------------------------ #


class MyFirstSchema(dy.Schema):
    a = dy.Integer(primary_key=True)
    b = dy.Integer()


class MySecondSchema(dy.Schema):
    a = dy.Integer(primary_key=True)
    b = dy.Integer(min=1)


class MyCollection(dy.Collection):
    first: dy.LazyFrame[MyFirstSchema]
    second: dy.LazyFrame[MySecondSchema]

    @dy.filter()
    def equal_primary_key(self) -> pl.LazyFrame:
        return self.first.join(self.second, on=self.common_primary_key())

    @dy.filter()
    def first_b_greater_second_b(self) -> pl.LazyFrame:
        return self.first.join(
            self.second, on=self.common_primary_key(), how="full", coalesce=True
        ).filter((pl.col("b") > pl.col("b_right")).fill_null(True))


class MyShufflingCollection(MyCollection):
    @dy.filter()
    def just_shuffle(self) -> pl.LazyFrame:
        return self.first.select(pl.col("a").shuffle())


class SimpleCollection(dy.Collection):
    first: dy.LazyFrame[MyFirstSchema]
    second: dy.LazyFrame[MySecondSchema]


# ------------------------------------------------------------------------------------ #
#                                         TESTS                                        #
# ------------------------------------------------------------------------------------ #


@pytest.fixture()
def data_without_filter_without_rule_violation() -> tuple[pl.LazyFrame, pl.LazyFrame]:
    first = pl.LazyFrame({"a": [1, 2, 3], "b": [1, 2, 3]})
    second = pl.LazyFrame({"a": [1, 2, 3], "b": [1, 2, 3]})
    return first, second


@pytest.fixture()
def data_without_filter_with_rule_violation() -> tuple[pl.LazyFrame, pl.LazyFrame]:
    first = pl.LazyFrame({"a": [1, 2, 1], "b": [1, 2, 3]})
    second = pl.LazyFrame({"a": [1, 2, 3], "b": [0, 1, 2]})
    return first, second


@pytest.fixture()
def data_with_filter_without_rule_violation() -> tuple[pl.LazyFrame, pl.LazyFrame]:
    first = pl.LazyFrame({"a": [1, 2, 3], "b": [1, 1, 3]})
    second = pl.LazyFrame({"a": [2, 3, 4, 5], "b": [1, 2, 3, 4]})
    return first, second


@pytest.fixture()
def data_with_filter_with_rule_violation() -> tuple[pl.LazyFrame, pl.LazyFrame]:
    first = pl.LazyFrame({"a": [1, 2, 3], "b": [1, 2, 3]})
    second = pl.LazyFrame({"a": [2, 3, 4, 5], "b": [0, 1, 2, 3]})
    return first, second


# -------------------------------------- FILTER -------------------------------------- #


@pytest.mark.parametrize("lazy", [False, True])
def test_filter_without_filter_without_rule_violation(
    data_without_filter_without_rule_violation: tuple[pl.LazyFrame, pl.LazyFrame],
    lazy: bool,
) -> None:
    out, failure = SimpleCollection.filter(
        {
            "first": data_without_filter_without_rule_violation[0],
            "second": data_without_filter_without_rule_violation[1],
        },
        lazy=lazy,
    )

    assert isinstance(out, SimpleCollection)
    assert_frame_equal(out.first, data_without_filter_without_rule_violation[0])
    assert_frame_equal(out.second, data_without_filter_without_rule_violation[1])
    assert len(failure["first"]) == 0
    assert len(failure["second"]) == 0


@pytest.mark.parametrize("lazy", [False, True])
def test_filter_without_filter_with_rule_violation(
    data_without_filter_with_rule_violation: tuple[pl.LazyFrame, pl.LazyFrame],
    lazy: bool,
) -> None:
    out, failure = SimpleCollection.filter(
        {
            "first": data_without_filter_with_rule_violation[0],
            "second": data_without_filter_with_rule_violation[1],
        },
        lazy=lazy,
    )

    assert isinstance(out, SimpleCollection)
    assert len(out.first.collect()) == 1
    assert len(out.second.collect()) == 2
    assert failure["first"].counts() == {"primary_key": 2}
    assert failure["second"].counts() == {"b|min": 1}


@pytest.mark.parametrize("lazy", [False, True])
def test_filter_with_filter_without_rule_violation(
    data_with_filter_without_rule_violation: tuple[pl.LazyFrame, pl.LazyFrame],
    lazy: bool,
) -> None:
    out, failure = MyCollection.filter(
        {
            "first": data_with_filter_without_rule_violation[0],
            "second": data_with_filter_without_rule_violation[1],
        },
        lazy=lazy,
    )

    assert isinstance(out, MyCollection)
    assert_frame_equal(out.first, pl.LazyFrame({"a": [3], "b": [3]}))
    assert_frame_equal(out.second, pl.LazyFrame({"a": [3], "b": [2]}))
    assert failure["first"].counts() == {
        "equal_primary_key": 1,
        "first_b_greater_second_b": 1,
    }
    assert failure["second"].counts() == {
        "equal_primary_key": 2,
        "first_b_greater_second_b": 1,
    }


@pytest.mark.parametrize("lazy", [False, True])
def test_filter_with_filter_with_rule_violation(
    data_with_filter_with_rule_violation: tuple[pl.LazyFrame, pl.LazyFrame],
    lazy: bool,
) -> None:
    out, failure = MyCollection.filter(
        {
            "first": data_with_filter_with_rule_violation[0],
            "second": data_with_filter_with_rule_violation[1],
        },
        lazy=lazy,
    )

    assert isinstance(out, MyCollection)
    assert_frame_equal(out.first, pl.LazyFrame({"a": [3], "b": [3]}))
    assert_frame_equal(out.second, pl.LazyFrame({"a": [3], "b": [1]}))
    assert failure["first"].counts() == {"equal_primary_key": 2}
    assert failure["second"].counts() == {"b|min": 1, "equal_primary_key": 2}


# -------------------------------- VALIDATE WITH DATA -------------------------------- #


@pytest.mark.parametrize("lazy", [False, True])
def test_validate_without_filter_without_rule_violation(
    data_without_filter_without_rule_violation: tuple[pl.LazyFrame, pl.LazyFrame],
    lazy: bool,
) -> None:
    data = {
        "first": data_without_filter_without_rule_violation[0],
        "second": data_without_filter_without_rule_violation[1],
    }
    assert SimpleCollection.is_valid(data)
    out = SimpleCollection.validate(data, lazy=lazy)

    assert isinstance(out, SimpleCollection)
    assert_frame_equal(out.first, data_without_filter_without_rule_violation[0])
    assert_frame_equal(out.second, data_without_filter_without_rule_violation[1])


def test_validate_without_filter_with_rule_violation_eager(
    data_without_filter_with_rule_violation: tuple[pl.LazyFrame, pl.LazyFrame],
) -> None:
    data = {
        "first": data_without_filter_with_rule_violation[0],
        "second": data_without_filter_with_rule_violation[1],
    }
    assert not SimpleCollection.is_valid(data)

    with pytest.raises(ValidationError, match=r"2 members failed validation") as exc:
        SimpleCollection.validate(data)

    exc.match(r"Member 'first' failed validation")
    exc.match(r"'primary_key' failed for 2 rows")
    exc.match(r"Member 'second' failed validation")
    exc.match(r"'min' failed for 1 rows")


def test_validate_with_single_member_rule_violation_eager() -> None:
    # Only the `second` member has a rule violation; the `first` member is valid.
    # This exercises the branch that skips members without failures while still
    # producing an error for the failing one.
    data = {
        "first": pl.LazyFrame({"a": [1, 2, 3], "b": [1, 2, 3]}),
        "second": pl.LazyFrame({"a": [1, 2, 3], "b": [0, 1, 2]}),
    }
    with pytest.raises(ValidationError, match=r"1 members failed validation") as exc:
        SimpleCollection.validate(data)

    exc.match(r"Member 'second' failed validation")
    exc.match(r"'min' failed for 1 rows")
    assert "Member 'first'" not in str(exc.value)


def test_validate_without_filter_with_rule_violation_lazy(
    data_without_filter_with_rule_violation: tuple[pl.LazyFrame, pl.LazyFrame],
) -> None:
    data = {
        "first": data_without_filter_with_rule_violation[0],
        "second": data_without_filter_with_rule_violation[1],
    }
    assert not SimpleCollection.is_valid(data)

    validated = SimpleCollection.validate(data, lazy=True)
    with pytest.raises(plexc.ComputeError):
        validated.collect_all()


def test_validate_with_filter_without_rule_violation_eager(
    data_with_filter_without_rule_violation: tuple[pl.LazyFrame, pl.LazyFrame],
) -> None:
    data = {
        "first": data_with_filter_without_rule_violation[0],
        "second": data_with_filter_without_rule_violation[1],
    }
    assert not MyCollection.is_valid(data)

    with pytest.raises(ValidationError, match=r"2 members failed validation") as exc:
        MyCollection.validate(data)

    exc.match(r"Member 'first' failed validation")
    exc.match(r"'equal_primary_key' failed for 1 rows")
    exc.match(r"'first_b_greater_second_b' failed for 1 rows")
    exc.match(r"Member 'second' failed validation")
    exc.match(r"'equal_primary_key' failed for 2 rows")


def test_validate_with_filter_without_rule_violation_lazy(
    data_with_filter_without_rule_violation: tuple[pl.LazyFrame, pl.LazyFrame],
) -> None:
    data = {
        "first": data_with_filter_without_rule_violation[0],
        "second": data_with_filter_without_rule_violation[1],
    }
    assert not MyCollection.is_valid(data)

    validated = MyCollection.validate(data, lazy=True)
    with pytest.raises(plexc.ComputeError):
        validated.collect_all()


def test_validate_with_filter_with_rule_violation_eager(
    data_with_filter_with_rule_violation: tuple[pl.LazyFrame, pl.LazyFrame],
) -> None:
    data = {
        "first": data_with_filter_with_rule_violation[0],
        "second": data_with_filter_with_rule_violation[1],
    }
    assert not MyCollection.is_valid(data)

    with pytest.raises(ValidationError, match=r"2 members failed validation") as exc:
        MyCollection.validate(data)

    exc.match(r"Member 'first' failed validation")
    exc.match(r"'equal_primary_key' failed for 2 rows")
    exc.match(r"Member 'second' failed validation")
    exc.match(r"'min' failed for 1 rows")


def test_validate_with_filter_with_rule_violation_lazy(
    data_with_filter_with_rule_violation: tuple[pl.LazyFrame, pl.LazyFrame],
) -> None:
    data = {
        "first": data_with_filter_with_rule_violation[0],
        "second": data_with_filter_with_rule_violation[1],
    }
    assert not MyCollection.is_valid(data)

    validated = MyCollection.validate(data, lazy=True)
    with pytest.raises(plexc.ComputeError):
        validated.collect_all()


def test_maintain_order() -> None:
    data = {
        "first": MyFirstSchema.sample(overrides={"a": range(100_000)}),
        "second": MySecondSchema.sample(overrides={"a": range(200_000)}),
    }

    # Ensure order is maintained in `filter`
    out, _ = MyShufflingCollection.filter(data)
    assert out.first.select("a").collect().to_series().is_sorted()
    assert out.second.select("a").collect().to_series().is_sorted()

    # Ensure order is maintained in `validate`
    out = MyShufflingCollection.validate(out.to_dict())
    assert out.first.select("a").collect().to_series().is_sorted()
    assert out.second.select("a").collect().to_series().is_sorted()


def test_unknown_rule_outcomes(
    data_without_filter_with_rule_violation: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    _, fails = MyCollection.filter(
        {
            "first": data_without_filter_with_rule_violation[0],
            "second": data_without_filter_with_rule_violation[1],
        }
    )
    assert fails["first"].details().to_dicts() == [
        {
            "a": 1,
            "b": 1,
            "a|nullability": "valid",
            "b|nullability": "valid",
            "equal_primary_key": "unknown",
            "first_b_greater_second_b": "unknown",
            "primary_key": "invalid",
        },
        {
            "a": 1,
            "b": 3,
            "a|nullability": "valid",
            "b|nullability": "valid",
            "equal_primary_key": "unknown",
            "first_b_greater_second_b": "unknown",
            "primary_key": "invalid",
        },
    ]

    assert fails["second"].details().to_dicts() == [
        {
            "a": 1,
            "b": 0,
            "primary_key": "valid",
            "a|nullability": "valid",
            "b|nullability": "valid",
            "b|min": "invalid",
            "equal_primary_key": "unknown",
            "first_b_greater_second_b": "unknown",
        },
        {
            "a": 3,
            "b": 2,
            "primary_key": "unknown",
            "a|nullability": "unknown",
            "b|nullability": "unknown",
            "b|min": "unknown",
            "equal_primary_key": "invalid",
            "first_b_greater_second_b": "valid",
        },
    ]


class NumberSchema(dy.Schema):
    a = dy.Int64(primary_key=True)


class NumberCollection(dy.Collection):
    first: dy.LazyFrame[NumberSchema]
    second: dy.LazyFrame[NumberSchema]

    @dy.filter()
    def complete_rows(self) -> pl.LazyFrame:
        return pl.concat([self.first, self.second]).drop_nulls().unique()


@pytest.mark.parametrize(
    ("data", "cast"),
    [
        ({"a": ["1", "2"]}, True),
        ({"a": [1.0, 2.5]}, True),
        ({"a": [1, 2], "extra": [None, "x"]}, False),
        ({"a": [1, 2], "extra": [None, "x"]}, True),
    ],
)
def test_is_valid_agrees_with_validate(data: dict[str, list], cast: bool) -> None:
    frames = {"first": pl.DataFrame(data), "second": pl.DataFrame({"a": [1, 2]})}
    NumberCollection.validate(frames, cast=cast)
    assert NumberCollection.is_valid(frames, cast=cast)
