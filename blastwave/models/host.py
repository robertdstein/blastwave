"""
Model for the host galaxy of a Source
"""

import logging

import pyarrow as pa
from pydantic import BaseModel

from blastwave.models.parquet import pydantic_to_arrow_schema

logger = logging.getLogger(__name__)

HOST_PREFIX = "host_"

# Crossmatch catalogs searched for a host, in order of preference
HOST_CATALOGS = ["NED", "DESI_DR1", "LSPSC", "PS1_DR2"]


class Host(BaseModel):
    """
    Model for the host galaxy associated with a Source
    """

    ra: float | None = None
    dec: float | None = None
    offset: float | None = None
    origin: str | None = None
    redshift: float | None = None
    redshift_error: float | None = None
    redshift_origin: str | None = None

    @classmethod
    def from_crossmatches(
        cls, crossmatches: dict[str, list[dict]] | None
    ) -> "Host | None":
        """
        Build a Host from the first crossmatch found, in HOST_CATALOGS order.

        :param crossmatches: Dictionary of crossmatches, keyed by catalog
        :return: Host object, or None if no catalog has a match
        """
        if not crossmatches:
            return None

        for key in HOST_CATALOGS:
            matches = crossmatches.get(key) or []

            if len(matches) == 0:
                continue

            match = matches[0]

            host = cls(
                ra=match.get("ra"),
                dec=match.get("dec"),
                offset=match.get("distance_arcsec"),
                origin=key,
            )

            if "z" in match:
                host.redshift = match["z"]
                host.redshift_error = match.get("z_unc", None)
                host.redshift_origin = f"{key}_{match['z_tech']}"

            return host

        return None

    def to_flat_dict(self, prefix: str = HOST_PREFIX) -> dict:
        """
        Flatten to a prefixed dictionary, for storage in a flat table.

        :param prefix: Prefix to prepend to each field name
        :return: Dictionary of prefixed host fields
        """
        return {f"{prefix}{key}": val for key, val in self.model_dump().items()}

    @classmethod
    def from_flat_dict(cls, data: dict, prefix: str = HOST_PREFIX) -> "Host | None":
        """
        Rebuild a Host from a flat, prefixed dictionary.

        :param data: Dictionary which may contain prefixed host fields
        :param prefix: Prefix prepended to each field name
        :return: Host object, or None if no host fields are populated
        """
        # pylint: disable=not-an-iterable  # pydantic model_fields is a dict
        fields = {name: data.get(f"{prefix}{name}") for name in cls.model_fields}

        if all(val is None for val in fields.values()):
            return None

        return cls(**fields)

    @classmethod
    def get_arrow_schema(cls, prefix: str = HOST_PREFIX) -> pa.Schema:
        """
        Function to return Arrow schema, with prefixed field names

        :param prefix: Prefix to prepend to each field name
        :return: Schema
        """
        schema = pydantic_to_arrow_schema(cls)
        return pa.schema([field.with_name(f"{prefix}{field.name}") for field in schema])
