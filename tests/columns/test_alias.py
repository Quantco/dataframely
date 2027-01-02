# Copyright (c) QuantCo 2025-2026
# SPDX-License-Identifier: BSD-3-Clause

import polars as pl
import pytest

import dataframely as dy
from dataframely.exc import ImplementationError


class AliasSchema(dy.Schema):
    a = dy.Int64(alias="hello world: col with space!")


def test_column_names() -> None:
    assert AliasSchema.column_names() == ["hello world: col with space!"]


def test_validation() -> None:
    df = pl.DataFrame({"hello world: col with space!": [1, 2]})
    assert AliasSchema.is_valid(df)


def test_create_empty() -> None:
    df = AliasSchema.create_empty()
    assert AliasSchema.is_valid(df)


def test_alias() -> None:
    assert AliasSchema.a.alias == "hello world: col with space!"


def test_alias_name() -> None:
    assert AliasSchema.a.name == "hello world: col with space!"


def test_alias_unset() -> None:
    no_alias_col = dy.Int32()
    assert no_alias_col.alias is None
    assert no_alias_col.name == ""


def test_empty_alias_is_a_column_name() -> None:
    class BlankHeader(dy.Schema):
        value = dy.Int64(alias="")

    assert BlankHeader.column_names() == [""]
    assert BlankHeader.value.name == ""
    assert BlankHeader.is_valid(pl.DataFrame({"": [1, 2]}))


def test_overriding_a_column_removes_its_empty_alias() -> None:
    class Parent(dy.Schema):
        value = dy.Int64(alias="")

    class Child(Parent):
        value = dy.Int64()

    assert Parent.column_names() == [""]
    assert Child.column_names() == ["value"]


def test_duplicate_empty_alias() -> None:
    with pytest.raises(ImplementationError, match="'' is duplicated"):

        class Duplicate(dy.Schema):
            first = dy.Int64(alias="")
            second = dy.Int64(alias="")


def test_duplicate_alias_same_schema() -> None:
    with pytest.raises(ImplementationError, match="'a' is duplicated"):

        class MySchema(dy.Schema):
            a = dy.Int64(alias="a")
            b = dy.String(alias="a")


def test_duplicate_alias_inherited_schema() -> None:
    class MySchema(dy.Schema):
        a = dy.Int64(alias="a")

    with pytest.raises(ImplementationError, match="'a'.*duplicated"):

        class MySchema2(MySchema):
            b = dy.Int64(alias="a")
