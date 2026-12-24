# Copyright (c) QuantCo 2025-2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import decimal
from typing import Any

import polars as pl

from dataframely._compat import sa, sa_TypeEngine
from dataframely._polars import PolarsDataType
from dataframely.random import Generator

from ._base import Check, Column
from ._mixins import OrdinalMixin
from ._utils import first_non_null, map_optional


class Decimal(OrdinalMixin[decimal.Decimal], Column):
    """A column of decimal values with given precision and scale."""

    def __init__(
        self,
        precision: int | None = None,
        scale: int = 0,
        *,
        nullable: bool = False,
        primary_key: bool = False,
        unique: bool = False,
        min: decimal.Decimal | int | None = None,
        min_exclusive: decimal.Decimal | int | None = None,
        max: decimal.Decimal | int | None = None,
        max_exclusive: decimal.Decimal | int | None = None,
        check: Check | None = None,
        alias: str | None = None,
        metadata: dict[str, Any] | None = None,
        description: str | None = None,
    ):
        """Initialize the column and its validation constraints.

        Args:
            precision: Maximum number of digits in each number.
            scale: Number of digits to the right of the decimal point in each number.
            nullable: Whether this column may contain null values.
                Explicitly set `nullable=True` if you want your column to be nullable.
            primary_key: Whether this column is part of the primary key of the schema.
                If `True`, `nullable` is automatically set to `False`.
            unique: Whether this column must contain unique values. Unlike `primary_key`,
                this checks uniqueness for this column independently. Multiple columns
                can each have `unique=True` without forming a composite constraint.
            min: The minimum value for decimals in this column (inclusive).
            min_exclusive: Like `min` but exclusive. May not be specified if `min`
                is specified and vice versa.
            max: The maximum value for decimals in this column (inclusive).
            max_exclusive: Like `max` but exclusive. May not be specified if `max`
                is specified and vice versa.
            check: A custom rule or multiple rules to run for this column. This can be:

                - A single callable that returns a non-aggregated boolean expression.
                  The name of the rule is derived from the callable name, or defaults to
                  "check" for lambdas.

                - A list of callables, where each callable returns a non-aggregated
                  boolean expression. The name of the rule is derived from the callable
                  name, or defaults to "check" for lambdas. Where multiple rules result
                  in the same name, the suffix __i is appended to the name.

                - A dictionary mapping rule names to callables, where each callable
                  returns a non-aggregated boolean expression.

                All rule names provided here are given the prefix `"check_"`.
            alias: An overwrite for this column's name which allows for using a column
                name that is not a valid Python identifier. Especially note that setting
                this option does _not_ allow to refer to the column with two different
                names, the specified alias is the only valid name.
            metadata: A dictionary of metadata to attach to the column.
            description: A human-readable description of the column.
        """
        if isinstance(min, int):
            min = decimal.Decimal(min)
        if isinstance(min_exclusive, int):
            min_exclusive = decimal.Decimal(min_exclusive)
        if isinstance(max, int):
            max = decimal.Decimal(max)
        if isinstance(max_exclusive, int):
            max_exclusive = decimal.Decimal(max_exclusive)

        if min is not None:
            _validate(min, precision, scale, "min")
        if min_exclusive is not None:
            _validate(min_exclusive, precision, scale, "min_exclusive")
        if max is not None:
            _validate(max, precision, scale, "max")
        if max_exclusive is not None:
            _validate(max_exclusive, precision, scale, "max_exclusive")

        super().__init__(
            nullable=nullable,
            primary_key=primary_key,
            unique=unique,
            min=min,
            min_exclusive=min_exclusive,
            max=max,
            max_exclusive=max_exclusive,
            check=check,
            alias=alias,
            metadata=metadata,
            description=description,
        )
        self.precision = precision
        self.scale = scale

    @property
    def dtype(self) -> pl.DataType:
        return pl.Decimal(self.precision, self.scale)

    def validate_dtype(self, dtype: PolarsDataType) -> bool:
        return (
            isinstance(dtype, pl.Decimal)
            and dtype.scale == self.scale
            and (self.precision is None or dtype.precision == self.precision)
        )

    def sqlalchemy_dtype(self, dialect: sa.Dialect) -> sa_TypeEngine:
        if self.scale and not self.precision:
            # While SQLAlchemy accepts precision=None, it seems to then ignore the scale.
            # In this case, we pass MS SQL Server's maximum precision of 38 to be safe.
            return sa.Numeric(38, self.scale)
        else:
            return sa.Numeric(self.precision, self.scale)

    @property
    def _python_type(self) -> Any:
        return decimal.Decimal

    def _pydantic_field_kwargs(self) -> dict[str, Any]:
        return {
            **super()._pydantic_field_kwargs(),
            "decimal_places": self.scale,
        }

    def _sample_unchecked(self, generator: Generator, n: int) -> pl.Series:
        # NOTE: Default precision to 38 for sampling, just like for SQL and Pyarrow
        precision = self.precision or 38

        # If the scale is 0, we can simply sample integers. We also _have_ to do so as
        # Python's built-in decimal does not allow a scale of 0.
        if self.scale == 0:
            return generator.sample_int(
                n,
                min=first_non_null(
                    map_optional(int, self.min),
                    map_optional(lambda x: int(x) + 1, self.min_exclusive),
                    default=max(-(2**63), -(10**precision - 1)),
                ),
                max=first_non_null(
                    map_optional(int, self.max_exclusive),
                    map_optional(lambda x: int(x) + 1, self.max),
                    default=min(2**63, 10**precision),
                ),
                null_probability=self._null_probability,
            ).cast(self.dtype)

        # Otherwise, we sample multiples of the smallest value that can be represented.
        # All bounds are multiples of it as their scale does not exceed the column's.
        # The active context must not be used here as it might round the bounds.
        ctx = decimal.Context(prec=precision)

        def units(value: decimal.Decimal) -> int:
            return int(value.scaleb(self.scale, context=ctx))

        low = first_non_null(
            map_optional(units, self.min),
            map_optional(lambda x: units(x) + 1, self.min_exclusive),
            default=-(10**precision - 1),
        )
        high = first_non_null(
            map_optional(units, self.max_exclusive),
            map_optional(lambda x: units(x) + 1, self.max),
            default=10**precision,
        )
        if high - low <= 2**63:
            # Sample offsets as integers since floats are not exact above 2**53.
            offsets = generator.sample_int(
                n, min=0, max=high - low, null_probability=self._null_probability
            )
            samples = offsets.cast(pl.Int128) + pl.Series([low], dtype=pl.Int128)
        else:
            # The range is too large for 64-bit integers. Floats are precise enough here
            # but values close to the bounds might be rounded to a value outside of them.
            samples = (
                generator.sample_float(
                    n,
                    min=float(low),
                    max=float(high),
                    null_probability=self._null_probability,
                )
                .cast(pl.Int128)
                .clip(low, high - 1)
            )
        # Decimals are built in Python since decimal arithmetic in older versions of polars
        # overflows for large values, even if the result can be represented.
        return pl.Series(
            [
                map_optional(
                    lambda x: decimal.Decimal(x).scaleb(-self.scale, context=ctx), value
                )
                for value in samples.to_list()
            ],
            dtype=pl.Decimal(38, self.scale),
        ).cast(self.dtype)


# --------------------------------------- UTILS -------------------------------------- #


def _validate(
    value: decimal.Decimal, precision: int | None, scale: int, name: str
) -> None:
    (_, digits, exponent) = value.as_tuple()
    if not isinstance(exponent, int):
        raise ValueError(f"Encountered 'inf' or 'NaN' for `{name}`.")
    if -exponent > scale:
        raise ValueError(f"Scale of `{name}` exceeds scale of column.")
    if precision is not None and _num_digits(digits, exponent) > precision - scale:
        raise ValueError(f"`{name}` exceeds precision of column.")


def _num_digits(digits: tuple[int, ...], exponent: int) -> int:
    if exponent >= 0:
        return len(digits) + exponent
    return max(len(digits) + exponent, 1)
