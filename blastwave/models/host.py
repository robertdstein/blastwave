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
HOST_CATALOGS = ["NED", "DESI_DR1", "LSDR10", "LSDR9", "PS1_DR2"]

# A galactic match is only taken as a host within this offset, in arcseconds
MAX_GALACTIC_OFFSET = 1.0

# Redshift fields of each host catalog, in order of preference: the redshift,
# the field giving its uncertainty, and the kind of redshift it is
REDSHIFT_KEYS: dict[str, list[tuple[str, str | None, str | None]]] = {
    "NED": [("z", "z_unc", None)],
    "DESI_DR1": [("z", "zerr", "SPEC")],
    "LSDR10": [("z_spec", None, "SPEC"), ("z_phot_median", "z_phot_std", "PHOT")],
    "LSDR9": [("z_spec", None, "SPEC"), ("z_phot_median", "z_phot_std", "PHOT")],
    "PS1_DR2": [("strm_z_phot", "strm_z_phot_err", "PHOT")],
}

# A photometric redshift is only taken where its uncertainty is below this
MAX_PHOTZ_STD = 0.05

# The Legacy Survey marks a missing redshift with this value
NULL_REDSHIFT = -99.0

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


def get_redshift_value(match: dict, key: str | None) -> float | None:
    """
    Get one redshift field of a crossmatch

    :param match: Crossmatch record
    :param key: Name of the field, or None where the catalog has no such field
    :return: Value of the field, or None where it is missing or null
    """
    if key is None:
        return None

    value = match.get(key)

    if value is None or value == NULL_REDSHIFT:
        return None

    return float(value)


def photz_accepted(error: float | None) -> bool:
    """
    Check whether a photometric redshift is precise enough to be used

    :param error: Uncertainty on the redshift
    :return: Boolean for whether the redshift is precise enough
    """
    return error is not None and 0.0 < error < MAX_PHOTZ_STD


def get_redshift(match: dict, catalog: str, spec_only: bool = False) -> dict:
    """
    Get the redshift fields of a crossmatch

    Each catalog names its fields differently and gives them in order of
    preference, so a spectroscopic redshift is taken ahead of a photometric
    one, and a catalog with no redshift at all has no entry. A photometric
    redshift is only taken where it is precise enough, whether the catalog
    itself is photometric or the match says so. A spectroscopic redshift
    fills `redshift` and `photz` alike, while any other kind fills `photz`
    alone. The origin names the catalog and the kind of redshift, which NED
    gives per match as `z_tech`.

    :param match: Crossmatch record
    :param catalog: Name of the catalog the match comes from
    :param spec_only: Take only a spectroscopic redshift
    :return: Redshift fields of the match, empty where it has no redshift
    """
    for redshift_key, error_key, kind in REDSHIFT_KEYS.get(catalog, []):
        redshift = get_redshift_value(match, redshift_key)

        if redshift is None:
            continue

        error = get_redshift_value(match, error_key)
        tech = match.get("z_tech") or kind
        kinds = {value.upper() for value in (kind, tech) if value is not None}
        spectroscopic = "SPEC" in kinds

        if not spectroscopic and "PHOT" in kinds and not photz_accepted(error):
            continue

        if spec_only and not spectroscopic:
            continue

        fields = {
            "photz": redshift,
            "photz_error": error,
            "redshift_origin": f"{catalog}_{tech}" if tech else catalog,
        }

        if spectroscopic:
            fields["redshift"] = redshift
            fields["redshift_error"] = error

        return fields

    return {}


def get_host_rank(match: dict, redshift: float | None) -> tuple[bool, float]:
    """
    Get the key a host candidate is ranked on

    A match within MIN_HOST_OFFSET ranks ahead of every match beyond it, being
    close enough to be the counterpart whatever its redshift. Past that floor
    the projected separation decides, so a nearby galaxy at a wide angle
    outranks a more distant one at a narrow angle. A match with no redshift
    has none to convert by, so its offset is scaled onto the same range by the
    limits the two kinds of match are judged against.

    :param match: Crossmatch record
    :param redshift: Redshift of the match
    :return: Whether the match is past the floor, and its separation in kpc
    """
    offset = get_offset(match)

    if redshift is not None and redshift >= MIN_GALAXY_REDSHIFT:
        separation = get_projected_distance(redshift, offset)
    else:
        separation = offset * MAX_HOST_DIST_KPC / MAX_HOST_OFFSET

    return offset >= MIN_HOST_OFFSET, separation


def is_viable_host(match: dict, redshift: float | None) -> bool:
    """
    Check whether a crossmatch can be taken as the host

    A match too far away to be the host is rejected, as is a known galactic
    object beyond the offset within which one is credible.

    :param match: Crossmatch record
    :param redshift: Redshift of the match
    :return: Boolean for whether the match can be the host
    """
    if not is_within_max_offset(match, redshift):
        return False

    return not (known_galactic(redshift) and get_offset(match) > MAX_GALACTIC_OFFSET)


def get_host_redshift(crossmatches: dict) -> dict:
    """
    Get the redshift fields of a host from all of its crossmatches

    Every catalog is checked for a spectroscopic redshift, in order of
    preference, before any of them is used for a photometric one. Within a
    catalog the match of least projected separation wins, and a match too far
    away to be the host is passed over.

    :param crossmatches: Dictionary of crossmatches, keyed by catalog
    :return: Redshift fields, empty where no catalog supplies one
    """
    for spec_only in (True, False):
        for catalog in HOST_CATALOGS:
            candidates = []

            for match in crossmatches.get(catalog, []):
                fields = get_redshift(match, catalog, spec_only=spec_only)

                if fields and is_viable_host(match, fields["photz"]):
                    rank = get_host_rank(match, fields["photz"])
                    candidates.append((rank, fields))

            if candidates:
                return min(candidates, key=lambda candidate: candidate[0])[1]

    return {}


def known_galactic(redshift: float | None) -> bool:
    """
    Check whether a crossmatch is a known galactic object, by its redshift.

    A zero or negative redshift is unphysical for a galaxy. A match with no
    redshift at all is unclassified, rather than known to be galactic.

    :param redshift: Redshift of the match
    :return: Boolean for whether the match is known to be galactic
    """
    return redshift is not None and redshift <= 0.0


def is_within_max_offset(match: dict, redshift: float | None) -> bool:
    """
    Check whether a crossmatch is close enough to be taken as a host.

    A foreground match is cut on its angular offset, and a galaxy on the
    projected separation of that offset at its redshift. The closest matches
    always count, as does a match with no redshift to judge its distance by.

    :param match: Crossmatch record
    :param redshift: Redshift of the match
    :return: Boolean for whether the match is close enough
    """
    offset = get_offset(match)

    if offset < MIN_HOST_OFFSET:
        return True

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
    photz: float | None = None
    photz_error: float | None = None
    redshift_origin: str | None = None

    @classmethod
    def from_crossmatches(
        cls, crossmatches: dict[str, list[dict]] | None
    ) -> "Host | None":
        """
        Build a Host from the first catalog in HOST_CATALOGS with a match.

        Within that catalog the match of least projected separation wins, and
        gives the position and offset. A match too far away to be the host is
        dropped first, so a catalog whose matches are all distant is passed
        over. The redshift is taken from every catalog in turn by
        `get_host_redshift`, so it need not come from the match that gives the
        position.

        :param crossmatches: Dictionary of crossmatches, keyed by catalog
        :return: Host object, or None if no match survives
        """
        if not crossmatches:
            return None

        for key in HOST_CATALOGS:
            candidates = []

            for match in crossmatches.get(key, []):
                redshift = get_redshift(match, key).get("photz")

                if is_viable_host(match, redshift):
                    candidates.append((get_host_rank(match, redshift), match))

            if not candidates:
                continue

            match = min(candidates, key=lambda candidate: candidate[0])[1]

            return cls(
                ra=match.get("ra"),
                dec=match.get("dec"),
                offset=match.get("distance_arcsec"),
                origin=key,
                **get_host_redshift(crossmatches),
            )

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
