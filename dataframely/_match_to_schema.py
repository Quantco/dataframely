# Copyright (c) QuantCo 2025-2026
# SPDX-License-Identifier: BSD-3-Clause

from typing import Literal

import polars as pl

from ._base_schema import ORIGINAL_COLUMN_PREFIX, BaseSchema
from .columns import Column
from .exc import SchemaError


def match_to_schema(
    lf: pl.LazyFrame,
    target: type[BaseSchema],
    *,
    casting: Literal["none", "lenient", "strict"],
) -> pl.LazyFrame:
    """Ensure that a lazy frame contains the columns of the schema with the dtypes specified by the schema."""

    def cast_none(lf: pl.LazyFrame, schema: pl.Schema) -> pl.LazyFrame:
        _validate_columns_exist(schema, target)
        _validate_dtypes(schema, target)
        return lf.select(target.column_names())

    def cast_lenient(lf: pl.LazyFrame, schema: pl.Schema) -> pl.LazyFrame:
        _validate_columns_exist(schema, target)
        # NOTE: We keep around the original columns for failure objects and
        #  to evaluate whether casting is successful.
        return lf.select(
            pl.col(target.column_names()).name.prefix(ORIGINAL_COLUMN_PREFIX),
            *[
                pl.col(name).pipe(_cast_if_required, schema[name], column, strict=False)
                for name, column in target.columns().items()
            ],
        )

    def cast_strict(lf: pl.LazyFrame, schema: pl.Schema) -> pl.LazyFrame:
        _validate_columns_exist(schema, target)
        return lf.select(
            pl.col(name).pipe(_cast_if_required, schema[name], column)
            for name, column in target.columns().items()
        )

    match casting:
        case "none":
            return lf.pipe_with_schema(cast_none)
        case "lenient":
            return lf.pipe_with_schema(cast_lenient)
        case "strict":
            return lf.pipe_with_schema(cast_strict)


# ------------------------------------------------------------------------------------ #


def _validate_columns_exist(actual: pl.Schema, target: type[BaseSchema]) -> None:
    actual_columns = set(actual.keys())
    target_columns = set(target.column_names())
    if missing := target_columns - actual_columns:
        raise SchemaError(
            f"{len(missing)} missing columns for schema '{target.__name__}': "
            + ", ".join(f"'{c}'" for c in sorted(missing))
        )


def _validate_dtypes(actual: pl.Schema, target: type[BaseSchema]) -> None:
    failures = {
        name: column
        for name, column in target.columns().items()
        if not column.validate_dtype(actual[name])
    }
    if failures:
        raise SchemaError(
            f"{len(failures)} columns with invalid dtype for schema '{target.__name__}': "
            + "\n".join(
                f" - '{name}', got: {actual[name]}, expected: {column}"
                for name, column in failures.items()
            )
        )


def _cast_if_required(
    expr: pl.Expr, current_dtype: pl.DataType, column: Column, *, strict: bool = True
) -> pl.Expr:
    if column.validate_dtype(current_dtype):
        return expr
    return _cast_expr(expr, current_dtype, column.dtype, strict=strict)


def _cast_expr(
    expr: pl.Expr,
    current_dtype: pl.DataType,
    target_dtype: pl.DataType,
    *,
    strict: bool,
) -> pl.Expr:
    # Polars 2 removed the cast from strings to date, datetime and time, so these casts
    # go through the corresponding parsing expressions instead. As before, values that
    # cannot be parsed raise in strict mode and become null otherwise.
    if current_dtype == pl.String:
        if target_dtype == pl.Date:
            return expr.str.to_date(strict=strict)
        if isinstance(target_dtype, pl.Datetime):
            # Parse in UTC and cast afterwards: a naive target needs the cast to drop the
            # time zone that offset-aware input brings, and a naive parse is not allowed
            # on expressions whose data may carry an offset.
            return expr.str.to_datetime(
                time_unit=target_dtype.time_unit,
                time_zone=target_dtype.time_zone or "UTC",
                strict=strict,
            ).cast(target_dtype, strict=strict)
        if target_dtype == pl.Time:
            return expr.str.to_time(strict=strict)
    return expr.cast(target_dtype, strict=strict)
