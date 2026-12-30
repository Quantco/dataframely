# Copyright (c) QuantCo 2025-2026
# SPDX-License-Identifier: BSD-3-Clause

import datetime
import textwrap

import polars as pl
import pytest

import dataframely as dy
from dataframely.experimental import infer_schema


def test_basic_types() -> None:
    df = pl.DataFrame(
        {
            "int_col": [1, 2, 3],
            "float_col": [1.0, 2.0, 3.0],
            "str_col": ["a", "b", "c"],
            "bool_col": [True, False, True],
        }
    )
    result = infer_schema(df, "BasicSchema")
    expected = textwrap.dedent("""\
        class BasicSchema(dy.Schema):
            int_col = dy.Int64()
            float_col = dy.Float64()
            str_col = dy.String()
            bool_col = dy.Bool()""")
    assert result == expected


def test_nullable_detection() -> None:
    df = pl.DataFrame(
        {
            "nullable_int": [1, None, 3],
            "non_nullable_int": [1, 2, 3],
        }
    )
    result = infer_schema(df, "NullableSchema")
    expected = textwrap.dedent("""\
        class NullableSchema(dy.Schema):
            nullable_int = dy.Int64(nullable=True)
            non_nullable_int = dy.Int64()""")
    assert result == expected


def test_datetime_types() -> None:
    df = pl.DataFrame(
        {
            "date_col": [datetime.date(2024, 1, 1)],
            "time_col": [datetime.time(12, 0, 0)],
            "datetime_col": [datetime.datetime(2024, 1, 1, 12, 0, 0)],
        }
    )
    result = infer_schema(df, schema_name="DatetimeSchema")
    expected = textwrap.dedent("""\
        class DatetimeSchema(dy.Schema):
            date_col = dy.Date()
            time_col = dy.Time()
            datetime_col = dy.Datetime()""")
    assert result == expected


def test_datetime_with_timezone() -> None:
    df = pl.DataFrame(
        {
            "utc_time": pl.Series([datetime.datetime(2024, 1, 1)]).dt.replace_time_zone(
                "UTC"
            ),
        }
    )
    result = infer_schema(df, schema_name="TzSchema")
    expected = textwrap.dedent("""\
        class TzSchema(dy.Schema):
            utc_time = dy.Datetime(time_zone="UTC")""")
    assert result == expected


def test_enum_type() -> None:
    df = pl.DataFrame(
        {
            "status": pl.Series(["active", "pending"]).cast(
                pl.Enum(["active", "pending", "inactive"])
            ),
        }
    )
    result = infer_schema(df, schema_name="EnumSchema")
    expected = textwrap.dedent("""\
        class EnumSchema(dy.Schema):
            status = dy.Enum(['active', 'pending', 'inactive'])""")
    assert result == expected


def test_decimal_type() -> None:
    df = pl.DataFrame(
        {
            "amount": pl.Series(["10.50"]).cast(pl.Decimal(precision=10, scale=2)),
        }
    )
    result = infer_schema(df, schema_name="DecimalSchema")
    expected = textwrap.dedent("""\
        class DecimalSchema(dy.Schema):
            amount = dy.Decimal(precision=10, scale=2)""")
    assert result == expected


def test_list_type() -> None:
    df = pl.DataFrame(
        {
            "tags": [["a", "b"], ["c"]],
        }
    )
    result = infer_schema(df, schema_name="ListSchema")
    expected = textwrap.dedent("""\
        class ListSchema(dy.Schema):
            tags = dy.List(dy.String())""")
    assert result == expected


def test_struct_type() -> None:
    df = pl.DataFrame(
        {
            "metadata": [{"key": "value"}, {"key": "other"}],
        }
    )
    result = infer_schema(df, schema_name="StructSchema")
    expected = textwrap.dedent("""\
        class StructSchema(dy.Schema):
            metadata = dy.Struct({"key": dy.String()})""")
    assert result == expected


def test_list_with_nullable_inner() -> None:
    df = pl.DataFrame({"names": [["Alice"], [None]]})
    result = infer_schema(df, schema_name="ListNullableInnerSchema")
    expected = textwrap.dedent("""\
        class ListNullableInnerSchema(dy.Schema):
            names = dy.List(dy.String(nullable=True))""")
    assert result == expected


def test_struct_with_nullable_field() -> None:
    df = pl.DataFrame({"data": [{"key": "value"}, {"key": None}]})
    result = infer_schema(df, schema_name="StructNullableFieldSchema")
    expected = textwrap.dedent("""\
        class StructNullableFieldSchema(dy.Schema):
            data = dy.Struct({"key": dy.String(nullable=True)})""")
    assert result == expected


def test_array_type() -> None:
    df = pl.DataFrame({"vector": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]}).cast(
        {"vector": pl.Array(pl.Float64(), 3)}
    )
    result = infer_schema(df, schema_name="ArraySchema")
    expected = textwrap.dedent("""\
        class ArraySchema(dy.Schema):
            vector = dy.Array(dy.Float64(), shape=3)""")
    assert result == expected


def test_invalid_identifier() -> None:
    df = pl.DataFrame(
        {
            "123invalid": ["test"],
        }
    )
    result = infer_schema(df, schema_name="InvalidIdSchema")
    expected = textwrap.dedent("""\
        class InvalidIdSchema(dy.Schema):
            _123invalid = dy.String(alias="123invalid")""")
    assert result == expected


def test_python_keyword() -> None:
    df = pl.DataFrame(
        {
            "class": ["test"],
        }
    )
    result = infer_schema(df, schema_name="KeywordSchema")
    expected = textwrap.dedent("""\
        class KeywordSchema(dy.Schema):
            class_ = dy.String(alias="class")""")
    assert result == expected


def test_schema_attribute_names() -> None:
    df = pl.DataFrame({"filter": [1], "filter_": [1], "dy": [1], "__x": [1]})
    result = infer_schema(df, schema_name="AttributeSchema")
    expected = textwrap.dedent("""\
        class AttributeSchema(dy.Schema):
            filter_ = dy.Int64(alias="filter")
            filter_1 = dy.Int64(alias="filter_")
            dy_ = dy.Int64(alias="dy")
            x = dy.Int64(alias="__x")""")
    assert result == expected


def test_no_columns() -> None:
    result = infer_schema(pl.DataFrame(), schema_name="EmptySchema")
    expected = textwrap.dedent("""\
        class EmptySchema(dy.Schema):
            pass""")
    assert result == expected


def test_all_integer_types() -> None:
    df = pl.DataFrame(
        {
            "i8": pl.Series([1], dtype=pl.Int8),
            "i16": pl.Series([1], dtype=pl.Int16),
            "i32": pl.Series([1], dtype=pl.Int32),
            "i64": pl.Series([1], dtype=pl.Int64),
            "u8": pl.Series([1], dtype=pl.UInt8),
            "u16": pl.Series([1], dtype=pl.UInt16),
            "u32": pl.Series([1], dtype=pl.UInt32),
            "u64": pl.Series([1], dtype=pl.UInt64),
        }
    )
    result = infer_schema(df, schema_name="IntSchema")
    assert "dy.Int8()" in result
    assert "dy.Int16()" in result
    assert "dy.Int32()" in result
    assert "dy.Int64()" in result
    assert "dy.UInt8()" in result
    assert "dy.UInt16()" in result
    assert "dy.UInt32()" in result
    assert "dy.UInt64()" in result


def test_float_types() -> None:
    df = pl.DataFrame(
        {
            "f32": pl.Series([1.0], dtype=pl.Float32),
            "f64": pl.Series([1.0], dtype=pl.Float64),
        }
    )
    result = infer_schema(df, schema_name="FloatSchema")
    assert "dy.Float32()" in result
    assert "dy.Float64()" in result


def test_invalid_schema_name_raises_error() -> None:
    df = pl.DataFrame({"col": [1]})
    with pytest.raises(
        ValueError, match="schema_name must be a valid Python identifier"
    ):
        infer_schema(df, "Invalid Name")


def test_default_schema_name() -> None:
    df = pl.DataFrame({"col": [1]})
    result = infer_schema(df)
    assert "class Schema(dy.Schema):" in result


def test_binary_type() -> None:
    df = pl.DataFrame({"data": pl.Series([b"hello"], dtype=pl.Binary)})
    result = infer_schema(df, schema_name="BinarySchema")
    assert "dy.Binary()" in result


def test_null_type() -> None:
    df = pl.DataFrame({"null_col": pl.Series([None, None], dtype=pl.Null)})
    result = infer_schema(df, schema_name="NullSchema")
    assert "dy.Any()" in result


def test_object_type() -> None:
    df = pl.DataFrame({"obj": pl.Series([object()], dtype=pl.Object)})
    result = infer_schema(df, schema_name="ObjectSchema")
    assert "dy.Object()" in result


def test_categorical_type() -> None:
    df = pl.DataFrame({"cat": pl.Series(["a", "b"]).cast(pl.Categorical())})
    result = infer_schema(df, schema_name="CatSchema")
    assert "dy.Categorical()" in result


def test_duration_type() -> None:
    df = pl.DataFrame(
        {"dur": pl.Series([datetime.timedelta(days=1)], dtype=pl.Duration)}
    )
    result = infer_schema(df, schema_name="DurSchema")
    assert "dy.Duration()" in result


def test_duration_with_time_unit_ms() -> None:
    df = pl.DataFrame(
        {"dur": pl.Series([datetime.timedelta(days=1)]).cast(pl.Duration("ms"))}
    )
    result = infer_schema(df, schema_name="DurSchema")
    assert 'time_unit="ms"' in result


def test_duration_with_time_unit_ns() -> None:
    df = pl.DataFrame(
        {"dur": pl.Series([datetime.timedelta(days=1)]).cast(pl.Duration("ns"))}
    )
    result = infer_schema(df, schema_name="DurSchema")
    assert 'time_unit="ns"' in result


def test_datetime_with_time_unit_ms() -> None:
    df = pl.DataFrame(
        {"dt": pl.Series([datetime.datetime(2024, 1, 1)]).cast(pl.Datetime("ms"))}
    )
    result = infer_schema(df, schema_name="DtSchema")
    assert 'time_unit="ms"' in result


def test_datetime_with_time_unit_ns() -> None:
    df = pl.DataFrame(
        {"dt": pl.Series([datetime.datetime(2024, 1, 1)]).cast(pl.Datetime("ns"))}
    )
    result = infer_schema(df, schema_name="DtSchema")
    assert 'time_unit="ns"' in result


def test_decimal_without_scale() -> None:
    df = pl.DataFrame(
        {"amount": pl.Series(["10"]).cast(pl.Decimal(precision=5, scale=0))}
    )
    result = infer_schema(df, schema_name="DecSchema")
    assert "precision=5" in result
    assert "scale=" not in result


def test_column_sanitization() -> None:
    df = pl.DataFrame({"$": ["test"], "valid": ["test"], "!!!": ["test"], "": ["test"]})
    result = infer_schema(df)
    assert 'column_0 = dy.String(alias="$")' in result
    assert 'column_2 = dy.String(alias="!!!")' in result
    assert 'column_3 = dy.String(alias="")' in result


def test_column_with_spaces() -> None:
    df = pl.DataFrame(
        {
            "col name": ["test"],
            "col_name": ["test"],
            "col@name": ["test"],
            "col_name_1": ["test"],
        }
    )
    result = infer_schema(df, schema_name="SpaceSchema")
    assert 'col_name = dy.String(alias="col name")' in result
    assert 'col_name_1 = dy.String(alias="col_name")' in result
    assert 'col_name_2 = dy.String(alias="col@name")' in result
    assert 'col_name_1_1 = dy.String(alias="col_name_1")' in result


def test_column_sanitization_conflict_with_existing() -> None:
    df = pl.DataFrame({"col_": ["test"], "col!": ["test"]})
    result = infer_schema(df, schema_name="ConflictSchema")
    expected = textwrap.dedent("""\
        class ConflictSchema(dy.Schema):
            col_ = dy.String()
            col_1 = dy.String(alias="col!")""")
    assert result == expected


@pytest.mark.parametrize(
    "df",
    [
        # Basic types
        pl.DataFrame(
            {
                "int_col": [1, 2, 3],
                "float_col": [1.0, 2.0, 3.0],
                "str_col": ["a", "b", "c"],
                "bool_col": [True, False, True],
            }
        ),
        # Nullable
        pl.DataFrame({"nullable_int": [1, None, 3], "non_nullable_int": [1, 2, 3]}),
        # Datetime types
        pl.DataFrame(
            {
                "date_col": [datetime.date(2024, 1, 1)],
                "time_col": [datetime.time(12, 0, 0)],
                "datetime_col": [datetime.datetime(2024, 1, 1, 12, 0, 0)],
            }
        ),
        # Enum
        pl.DataFrame(
            {
                "status": pl.Series(["active", "pending"]).cast(
                    pl.Enum(["active", "pending", "inactive"])
                )
            }
        ),
        # List
        pl.DataFrame({"tags": [["a", "b"], ["c"]]}),
        # Struct
        pl.DataFrame({"metadata": [{"key": "value"}]}),
        # Array
        pl.DataFrame({"vector": [[1.0, 2.0, 3.0]]}).cast(
            {"vector": pl.Array(pl.Float64(), 3)}
        ),
        # Invalid identifiers and keywords
        pl.DataFrame({"123invalid": ["test"], "class": ["test"]}),
        # Names that schemas already use or ignore
        pl.DataFrame({"filter": [1], "validate": [1], "columns": [1], "is_valid": [1]}),
        pl.DataFrame({"dy": [1], "b": [1]}),
        pl.DataFrame({"__a": [1], "__1": [1], "__class": [1], "__init__": [1]}),
        pl.DataFrame(),
        # Decimal
        pl.DataFrame(
            {"amount": pl.Series(["10.50"]).cast(pl.Decimal(precision=10, scale=2))}
        ),
        # Nested types
        pl.DataFrame({"nested_list": [[["a", "b"]]]}),
        pl.DataFrame({"nested_struct": [{"outer": {"inner": "value"}}]}),
        # Nullable inner types
        pl.DataFrame({"list_with_nulls": [["a"], [None]]}),
        pl.DataFrame({"struct_with_nulls": [{"key": "value"}, {"key": None}]}),
        # Names requiring escaping
        pl.DataFrame(
            {
                'a"b': ["test"],
                "a'b": ["test"],
                "a'\"b": ["test"],
                "a\\b": ["test"],
                "a\nb": ["test"],
                "a\\": ["test"],
            }
        ),
        pl.DataFrame({"s": [{'a"b': "x", "a\\nb\n": "y"}]}),
    ],
)
def test_inferred_schema_validates_dataframe(df: pl.DataFrame) -> None:
    code = infer_schema(df, "TestSchema")
    namespace: dict = {"dy": dy}
    exec(code, namespace)  # noqa: S102
    schema = namespace["TestSchema"]
    assert schema.column_names() == df.columns
    assert schema.is_valid(df)


_INJECTION_PAYLOAD = 'x")\n    INJECTED = True  #'


@pytest.mark.parametrize(
    "df",
    [
        pl.DataFrame({_INJECTION_PAYLOAD: ["test"]}),
        pl.DataFrame({"s": [{_INJECTION_PAYLOAD: "test"}]}),
    ],
)
def test_no_code_injection_via_names(df: pl.DataFrame) -> None:
    code = infer_schema(df, "TestSchema")
    namespace: dict = {"dy": dy}
    exec(code, namespace)  # noqa: S102
    schema = namespace["TestSchema"]
    assert not hasattr(schema, "INJECTED")
    assert schema.is_valid(df)


def test_escaped_alias_formatting() -> None:
    df = pl.DataFrame({'a"b': ["test"], "a'b": ["test"], "a\nb": ["test"]})
    result = infer_schema(df, schema_name="EscapeSchema")
    expected = textwrap.dedent("""\
        class EscapeSchema(dy.Schema):
            a_b = dy.String(alias='a"b')
            a_b_1 = dy.String(alias="a'b")
            a_b_2 = dy.String(alias="a\\nb")""")
    assert result == expected
