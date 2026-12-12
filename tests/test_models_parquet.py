"""
Tests for pydantic_to_arrow_schema
"""

# pylint: disable=missing-function-docstring

import unittest

import pyarrow as pa
from pydantic import BaseModel

from blastwave.models import Observation, pydantic_to_arrow_schema
from blastwave.models.parquet import unwrap_optional
from blastwave.models.source import Source


class TestPydanticToArrowSchema(unittest.TestCase):
    """
    Tests for pydantic_to_arrow_schema
    """

    def test_basic_type_mapping(self):
        schema = pydantic_to_arrow_schema(Observation)
        self.assertEqual(schema.field("jd").type, pa.float64())
        self.assertEqual(schema.field("magpsf").type, pa.float64())
        self.assertEqual(schema.field("band").type, pa.string())
        self.assertEqual(schema.field("isdiffpos").type, pa.bool_())

    def test_unmapped_type_falls_back_to_string(self):
        # det_type is a Literal[...] annotation, not in PYDANTIC_TO_ARROW
        schema = pydantic_to_arrow_schema(Observation)
        self.assertEqual(schema.field("det_type").type, pa.string())

    def test_optional_fields_unwrap_inner_type(self):
        # Source.source_redshift is `float | None`
        schema = pydantic_to_arrow_schema(Source)
        self.assertEqual(schema.field("source_redshift").type, pa.float64())

    def test_optional_unwraps_whichever_side_is_none(self):
        # `None | float` puts None first in __args__, unlike `float | None`
        class ReversedOptional(BaseModel):
            """Model with None written before the type"""

            value: None | float

        schema = pydantic_to_arrow_schema(ReversedOptional)
        self.assertEqual(schema.field("value").type, pa.float64())

    def test_excludes_computed_fields_by_default(self):
        schema = pydantic_to_arrow_schema(Source)
        self.assertNotIn("ndethist", schema.names)

    def test_includes_primitive_computed_fields_when_requested(self):
        schema = pydantic_to_arrow_schema(Source, include_computed=True)
        self.assertIn("ndethist", schema.names)
        self.assertEqual(schema.field("ndethist").type, pa.int64())
        self.assertIn("peak_mag", schema.names)
        self.assertEqual(schema.field("peak_mag").type, pa.float64())

    def test_skips_non_primitive_computed_fields(self):
        # `filters` is a computed list[str] field, which has no arrow mapping
        schema = pydantic_to_arrow_schema(Source, include_computed=True)
        self.assertNotIn("filters", schema.names)

    def test_includes_optional_computed_fields(self):
        # `redshift` is a computed `float | None` field
        schema = pydantic_to_arrow_schema(Source, include_computed=True)
        self.assertEqual(schema.field("redshift").type, pa.float64())
        self.assertEqual(schema.field("redshift_origin").type, pa.string())

    def test_all_fields_nullable(self):
        schema = pydantic_to_arrow_schema(Observation)
        for field in schema:
            self.assertTrue(field.nullable)


class TestUnwrapOptional(unittest.TestCase):
    """
    Tests for unwrap_optional
    """

    def test_strips_none_from_union(self):
        self.assertEqual(unwrap_optional(float | None), float)
        self.assertEqual(unwrap_optional(str | None), str)

    def test_leaves_plain_types_unchanged(self):
        self.assertEqual(unwrap_optional(float), float)

    def test_leaves_generic_aliases_unchanged(self):
        # list[str] must not be unwrapped to str, or it would be stored
        self.assertEqual(unwrap_optional(list[str]), list[str])

    def test_leaves_multi_member_unions_unchanged(self):
        annotation = int | str | None
        self.assertEqual(unwrap_optional(annotation), annotation)


class TestSourceArrowSchema(unittest.TestCase):
    """
    Tests for Source.get_arrow_schema, which flattens the host
    """

    def test_host_stored_as_flat_columns(self):
        schema = Source.get_arrow_schema()
        self.assertNotIn("host", schema.names)
        self.assertEqual(schema.field("host_ra").type, pa.float64())
        self.assertEqual(schema.field("host_dec").type, pa.float64())
        self.assertEqual(schema.field("host_offset").type, pa.float64())
        self.assertEqual(schema.field("host_origin").type, pa.string())
        self.assertEqual(schema.field("host_redshift").type, pa.float64())


if __name__ == "__main__":
    unittest.main()
