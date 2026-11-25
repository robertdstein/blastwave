"""
Script for converting Pydantic models to PyArrow schemas for Parquet serialization
"""

import types
import typing

import pyarrow as pa
from pydantic import BaseModel

# Keyed by annotation, which pydantic gives as a type expression rather than a
# type, so it can also be a union or a generic alias like `float | None`
PYDANTIC_TO_ARROW: dict[object, pa.DataType] = {
    float: pa.float64(),
    int: pa.int64(),
    str: pa.string(),
    bool: pa.bool_(),
}


def unwrap_optional(annotation: typing.Any) -> typing.Any:
    """
    Strip None from an optional annotation, leaving the inner type.

    Non-union annotations (e.g. list[str], Literal[...]) are returned unchanged.

    :param annotation: Type annotation
    :return: Annotation with None stripped out
    """
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(annotation) if a is not types.NoneType]
        if len(args) == 1:
            return args[0]
    return annotation


def pydantic_to_arrow_schema(
    model: type[BaseModel], include_computed: bool = False
) -> pa.Schema:
    """
    Convert a Pydantic model to an Arrow schema

    :param model: BaseModel
    :param include_computed: bool indicating whether to include computed fields
    :return: PyArrow schema
    """
    fields = []

    for name, field in model.model_fields.items():
        annotation = field.annotation
        if annotation is None:
            continue

        annotation = unwrap_optional(annotation)

        arrow_type = PYDANTIC_TO_ARROW.get(annotation, pa.string())
        fields.append(pa.field(name, arrow_type, nullable=True))

    if include_computed:
        for name, computed_field in model.model_computed_fields.items():
            annotation = unwrap_optional(computed_field.return_type)

            # Skip derived lists etc
            if annotation not in PYDANTIC_TO_ARROW:
                continue

            fields.append(pa.field(name, PYDANTIC_TO_ARROW[annotation], nullable=True))

    return pa.schema(fields)
