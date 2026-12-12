"""
Model for the host galaxy of a Source
"""

import logging

import pyarrow as pa
from pydantic import BaseModel

from blastwave.models.parquet import pydantic_to_arrow_schema

logger = logging.getLogger(__name__)

HOST_PREFIX = "host_"

# Crossmatch catalogs searched for a host, in tiebreak order
HOST_CATALOGS = ["NED", "DESI_DR1", "LSPSC", "PS1_DR2"]

# A star is only taken as a host within this offset, in arcseconds
MAX_STAR_OFFSET = 1.0


def get_offset(match: dict) -> float:
    """
    Get the offset of a crossmatch, in arcseconds

    :param match: Crossmatch record
    :return: Offset in arcseconds, or infinity if the match has none
    """
    offset = match.get("distance_arcsec")
    return float(offset) if offset is not None else float("inf")


def is_star(match: dict) -> bool:
    """
    Check whether a crossmatch is a star, by its redshift.

    A zero or negative redshift is unphysical for a galaxy. A match with no
    redshift at all is not classified, and so is not a star.

    :param match: Crossmatch record
    :return: Boolean for whether the match is a star
    """
    redshift = match.get("z")
    return redshift is not None and redshift <= 0.0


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
        Build a Host from the nearest crossmatch, ignoring distant stars.

        Matches across HOST_CATALOGS are ranked by offset, after dropping any
        star further than MAX_STAR_OFFSET away. Ties are broken by the
        HOST_CATALOGS order.

        :param crossmatches: Dictionary of crossmatches, keyed by catalog
        :return: Host object, or None if no match survives
        """
        if not crossmatches:
            return None

        candidates = [
            (key, match)
            for key in HOST_CATALOGS
            for match in crossmatches.get(key, [])
            if not (is_star(match) and get_offset(match) > MAX_STAR_OFFSET)
        ]

        if not candidates:
            return None

        key, match = min(candidates, key=lambda candidate: get_offset(candidate[1]))

        host = cls(
            ra=match.get("ra"),
            dec=match.get("dec"),
            offset=match.get("distance_arcsec"),
            origin=key,
        )

        if "z" in match:
            host.redshift = match["z"]
            host.redshift_error = match.get("z_unc", None)
            tech = match.get("z_tech")
            host.redshift_origin = f"{key}_{tech}" if tech else key

        return host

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
