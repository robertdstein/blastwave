"""
Model for the host galaxy of a Source
"""

import logging

import pyarrow as pa
from pydantic import BaseModel

from blastwave.models.parquet import pydantic_to_arrow_schema
from blastwave.utils.cosmology import get_projected_distance

logger = logging.getLogger(__name__)

HOST_PREFIX = "host_"

# Crossmatch catalogs searched for a host, in order of preference
HOST_CATALOGS = ["NED", "DESI_DR1", "LSPSC", "PS1_DR2"]

# A galactic match is only taken as a host within this offset, in arcseconds
MAX_GALACTIC_OFFSET = 1.0

# Redshift field of each host catalog, the field giving its uncertainty, and
# the kind of redshift it provides, where NED labels each match itself
REDSHIFT_KEYS = {
    "NED": ("z", "z_unc", None),
    "DESI_DR1": ("z", "zerr", "SPEC"),
    "PS1_DR2": ("strm_z_phot", "strm_z_phot_err", "PHOT"),
}

# A match within this offset is always taken as a host, in arcseconds
MIN_HOST_OFFSET = 1.0

# A foreground match is only taken as a host within this offset, in arcseconds
MAX_HOST_OFFSET = 2.0

# A galaxy is only taken as a host within this projected separation, in kpc
MAX_HOST_DIST_KPC = 20.0

# Redshift above which a match is a galaxy at a cosmological distance
MIN_GALAXY_REDSHIFT = 0.001


def get_offset(match: dict) -> float:
    """
    Get the offset of a crossmatch, in arcseconds

    :param match: Crossmatch record
    :return: Offset in arcseconds, or infinity if the match has none
    """
    offset = match.get("distance_arcsec")
    return float(offset) if offset is not None else float("inf")


def get_redshift(
    match: dict, catalog: str
) -> tuple[float | None, float | None, str | None]:
    """
    Get the redshift of a crossmatch, its uncertainty and its origin

    Each catalog names both fields differently, and a catalog with no redshift
    at all has no entry. The origin names the catalog and the kind of redshift,
    which NED gives per match as `z_tech`.

    :param match: Crossmatch record
    :param catalog: Name of the catalog the match comes from
    :return: Redshift, its uncertainty and its origin, None where there is none
    """
    keys = REDSHIFT_KEYS.get(catalog)

    if keys is None:
        return None, None, None

    redshift_key, error_key, kind = keys
    tech = match.get("z_tech") or kind

    return (
        match.get(redshift_key),
        match.get(error_key),
        f"{catalog}_{tech}" if tech else catalog,
    )


def known_galactic(match: dict) -> bool:
    """
    Check whether a crossmatch is a known galactic object, by its redshift.

    A zero or negative redshift is unphysical for a galaxy. A match with no
    redshift at all is unclassified, rather than known to be galactic.

    :param match: Crossmatch record
    :return: Boolean for whether the match is known to be galactic
    """
    redshift = match.get("z")
    return redshift is not None and redshift <= 0.0


def is_within_max_offset(match: dict) -> bool:
    """
    Check whether a crossmatch is close enough to be taken as a host.

    A foreground match is cut on its angular offset, and a galaxy on the
    projected separation of that offset at its redshift. The closest matches
    always count, as does a match with no redshift to judge its distance by.

    :param match: Crossmatch record
    :return: Boolean for whether the match is close enough
    """
    offset = get_offset(match)

    if offset < MIN_HOST_OFFSET:
        return True

    redshift = match.get("z")

    if redshift is None:
        return True

    if redshift < MIN_GALAXY_REDSHIFT:
        return offset < MAX_HOST_OFFSET

    return get_projected_distance(redshift, offset) < MAX_HOST_DIST_KPC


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
        Build a Host from the first catalog in HOST_CATALOGS with a match.

        Within that catalog the nearest match wins. A match too far away to be
        the host is dropped first, so a catalog whose matches are all distant
        is passed over.

        :param crossmatches: Dictionary of crossmatches, keyed by catalog
        :return: Host object, or None if no match survives
        """
        if not crossmatches:
            return None

        for key in HOST_CATALOGS:
            matches = [
                match
                for match in crossmatches.get(key, [])
                if is_within_max_offset(match)
                and not (
                    known_galactic(match) and get_offset(match) > MAX_GALACTIC_OFFSET
                )
            ]

            if not matches:
                continue

            match = min(matches, key=get_offset)

            host = cls(
                ra=match.get("ra"),
                dec=match.get("dec"),
                offset=match.get("distance_arcsec"),
                origin=key,
            )

            redshift, redshift_error, redshift_origin = get_redshift(match, key)

            if redshift is not None:
                host.redshift = redshift
                host.redshift_error = redshift_error
                host.redshift_origin = redshift_origin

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
