# Copyright (c) QuantCo 2025-2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import warnings
from copy import copy
from typing import Any, cast

import polars as pl

from dataframely._compat import sa, sa_TypeEngine
from dataframely.random import Generator

from ._base import Check, Column
from .list import _list_primary_key_check


class Array(Column):
    """A fixed-shape array column."""

    def __init__(
        self,
        inner: Column,
        shape: int | tuple[int, ...],
        *,
        nullable: bool = False,
        primary_key: bool = False,
        unique: bool = False,
        check: Check | None = None,
        alias: str | None = None,
        metadata: dict[str, Any] | None = None,
        description: str | None = None,
    ):
        """Initialize the column and its validation constraints.

        Args:
            inner: The inner column type.
            shape: The shape of the array.
            nullable: Whether this column may contain null values.
            primary_key: Whether this column is part of the primary key of the schema.
            unique: Whether this column must contain unique values. Unlike `primary_key`,
                this checks uniqueness for this column independently. Multiple columns
                can each have `unique=True` without forming a composite constraint.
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
        super().__init__(
            nullable=nullable,
            primary_key=primary_key,
            unique=unique,
            check=check,
            alias=alias,
            metadata=metadata,
            description=description,
        )
        self.inner = inner
        self.shape = shape if isinstance(shape, tuple) else (shape,)

    def _bind(self, schema: str, name: str) -> None:
        super()._bind(schema, name)
        self.inner = copy(self.inner)
        self.inner._bind(schema, f"{name}.inner")

    @property
    def dtype(self) -> pl.DataType:
        return pl.Array(self.inner.dtype, self.shape)

    def validation_rules(self, expr: pl.Expr) -> dict[str, pl.Expr]:
        def all_elements(inner_expr: pl.Expr) -> pl.Expr:
            # The elements of a multi-dimensional array are arrays themselves, so the
            # inner rules must be applied one dimension further down for every extra
            # dimension.
            for _ in range(len(self.shape) - 1):
                inner_expr = pl.element().arr.eval(inner_expr).arr.all()
            return expr.arr.eval(inner_expr).arr.all()

        inner_rules = {
            f"inner_{rule_name}": all_elements(inner_expr)
            for rule_name, inner_expr in self.inner.validation_rules(
                pl.element()
            ).items()
        }

        array_rules: dict[str, pl.Expr] = {}
        if (rule := _list_primary_key_check(expr.arr, self.inner)) is not None:
            array_rules["primary_key"] = rule
        if self.unique:
            # Wrap the column in a struct to make `is_unique` work with arrays:
            # https://github.com/pola-rs/polars/issues/27286
            array_rules["unique"] = pl.struct(expr).is_unique()

        return {
            **super().validation_rules(expr),
            **array_rules,
            **inner_rules,
        }

    def sqlalchemy_dtype(self, dialect: sa.Dialect) -> sa_TypeEngine:
        match dialect.name:
            case "postgresql":
                # Note that the length of the array in each dimension is not supported in SQLAlchemy
                # That is because PostgreSQL does not enforce the length anyway
                return sa.ARRAY(
                    self.inner.sqlalchemy_dtype(dialect), dimensions=len(self.shape)
                )
            case _:
                raise NotImplementedError(
                    f"SQL column cannot have 'Array' type for dialect '{dialect}'."
                )

    def _arrow_nullability(self) -> tuple[bool, list[Any]]:
        # Multi-dimensional arrays are nested fixed-size lists in Arrow, one level per
        # dimension. Only the innermost field carries the inner column's nullability; the
        # intermediate dimensions are always nullable (matching polars).
        nullability = self.inner._arrow_nullability()
        for _ in range(len(self.shape) - 1):
            nullability = (True, [nullability])
        return (self.nullable, [nullability])

    @property
    def _python_type(self) -> Any:
        inner_type = self.inner.pydantic_field()
        return list[inner_type]  # type: ignore

    def _pydantic_field_kwargs(self) -> dict[str, Any]:
        if len(self.shape) != 1:
            warnings.warn(
                "Multi-dimensional arrays are flattened for pydantic validation."
            )

        return {
            **super()._pydantic_field_kwargs(),
            "min_length": math.prod(self.shape),
            "max_length": math.prod(self.shape),
        }

    def _sample_unchecked(self, generator: Generator, n: int) -> pl.Series:
        # Sample the inner elements in a flat series
        n_elements = n * math.prod(self.shape)
        all_elements = self.inner.sample(generator, n_elements)

        # For complex inner types (List, Array), reshape doesn't work properly
        # because it tries to reshape based on primitive element count, not the
        # count of complex elements. We need to manually chunk and construct.
        inner_dtype = self.inner.dtype
        if isinstance(inner_dtype, (pl.List, pl.Array)):
            # Chunk the elements into groups of shape size
            chunk_size = math.prod(self.shape)
            chunks = []
            for i in range(n):
                start = i * chunk_size
                chunk = all_elements.slice(start, chunk_size).to_list()
                chunks.append(chunk)
            result = pl.Series(chunks, dtype=self.dtype)
        else:
            # For scalar and struct types, reshape works correctly
            result = all_elements.reshape((n, *self.shape))

        # Finally, apply a null mask
        return generator._apply_null_mask(
            result,
            null_probability=self._null_probability,
        )

    def _attributes_match(
        self, lhs: Any, rhs: Any, name: str, column_expr: pl.Expr
    ) -> bool:
        if name == "inner":
            return cast(Column, lhs).matches(cast(Column, rhs), pl.element())
        return super()._attributes_match(lhs, rhs, name, column_expr)
