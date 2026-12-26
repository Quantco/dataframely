# Copyright (c) QuantCo 2025-2026
# SPDX-License-Identifier: BSD-3-Clause

import warnings as _warnings
from importlib import metadata as _metadata

try:
    __version__ = _metadata.version(__name__)
except _metadata.PackageNotFoundError as e:  # pragma: no cover
    _warnings.warn(f"Could not determine version of {__name__}\n{e!s}", stacklevel=2)
    __version__ = "unknown"

from . import random
from ._filter import filter
from ._rule import rule
from ._typing import DataFrame, LazyFrame
from .collection import Collection, CollectionMember
from .columns import (
    Any,
    Array,
    Binary,
    Bool,
    Categorical,
    Column,
    Date,
    Datetime,
    Decimal,
    Duration,
    Enum,
    Float,
    Float32,
    Float64,
    Int8,
    Int16,
    Int32,
    Int64,
    Integer,
    List,
    Object,
    String,
    Struct,
    Time,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
)
from .config import Config
from .exc import SchemaError, ValidationError
from .filter_result import FailureInfo
from .functional import (
    concat_collection_members,
    require_relationship_one_to_at_least_one,
    require_relationship_one_to_one,
)
from .schema import Schema

__all__ = [
    "random",
    "filter",
    "rule",
    "DataFrame",
    "LazyFrame",
    "Collection",
    "CollectionMember",
    "Config",
    "SchemaError",
    "ValidationError",
    "FailureInfo",
    "concat_collection_members",
    "require_relationship_one_to_at_least_one",
    "require_relationship_one_to_one",
    "Schema",
    "Any",
    "Binary",
    "Bool",
    "Categorical",
    "Column",
    "Date",
    "Datetime",
    "Decimal",
    "Duration",
    "Time",
    "Enum",
    "Float",
    "Float32",
    "Float64",
    "Int8",
    "Int16",
    "Int32",
    "Int64",
    "Integer",
    "UInt8",
    "UInt16",
    "UInt32",
    "UInt64",
    "String",
    "Struct",
    "List",
    "Array",
    "Object",
]
