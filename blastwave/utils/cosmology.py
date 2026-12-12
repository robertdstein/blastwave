"""
Cosmological conversions
"""

from astropy.cosmology.realizations import Planck18

# Cosmology for converting an angular offset to a projected separation
COSMOLOGY = Planck18


def get_kpc_per_arcsec(redshift: float) -> float:
    """
    Get the projected scale at a redshift, in kpc per arcsecond

    :param redshift: Redshift of the object
    :return: Projected scale, in kpc per arcsecond
    """
    return float(COSMOLOGY.kpc_proper_per_arcmin(redshift).value) / 60.0


def get_projected_distance(redshift: float, offset: float) -> float:
    """
    Get the projected separation of an angular offset at a redshift.

    The separation is a proper one, at the angular diameter distance of the
    redshift.

    :param redshift: Redshift of the object
    :param offset: Angular offset, in arcseconds
    :return: Projected separation, in kpc
    """
    return float(offset) * get_kpc_per_arcsec(redshift)
