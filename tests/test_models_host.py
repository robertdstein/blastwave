"""
Tests for the Host model
"""

# pylint: disable=missing-function-docstring

import unittest

from blastwave.models import Host
from blastwave.models.host import (
    MAX_HOST_DIST_KPC,
    MAX_HOST_OFFSET,
    MIN_HOST_OFFSET,
    NULL_REDSHIFT,
    get_host_rank,
    get_offset,
    get_redshift,
    is_viable_host,
)
from blastwave.utils.cosmology import get_kpc_per_arcsec


class TestHostFromCrossmatches(unittest.TestCase):
    """
    Tests for Host.from_crossmatches
    """

    def test_none_when_no_crossmatches(self):
        self.assertIsNone(Host.from_crossmatches(None))
        self.assertIsNone(Host.from_crossmatches({}))

    def test_none_when_all_catalogs_empty(self):
        self.assertIsNone(Host.from_crossmatches({"NED": [], "PS1_DR2": []}))

    def test_position_and_offset_recorded(self):
        host = Host.from_crossmatches(
            {
                "PS1_DR2": [
                    {"ra": 150.001, "dec": 20.002, "distance_arcsec": 1.4},
                ]
            }
        )
        self.assertEqual(host.ra, 150.001)
        self.assertEqual(host.dec, 20.002)
        self.assertEqual(host.offset, 1.4)
        self.assertEqual(host.origin, "PS1_DR2")
        self.assertIsNone(host.redshift)

    def test_redshift_recorded_when_present(self):
        host = Host.from_crossmatches(
            {
                "DESI_DR1": [
                    {
                        "ra": 150.0,
                        "dec": 20.0,
                        "distance_arcsec": 0.8,
                        "z": 0.05,
                        "zerr": 0.001,
                    }
                ]
            }
        )
        self.assertEqual(host.redshift, 0.05)
        self.assertEqual(host.redshift_error, 0.001)
        self.assertEqual(host.redshift_origin, "DESI_DR1_SPEC")

    def test_catalog_hierarchy_beats_distance(self):
        # NED outranks DESI_DR1, even though the DESI match is nearer
        host = Host.from_crossmatches(
            {
                "DESI_DR1": [{"distance_arcsec": 0.8}],
                "NED": [{"distance_arcsec": 2.0}],
            }
        )
        self.assertEqual(host.origin, "NED")
        self.assertEqual(host.offset, 2.0)

    def test_nearest_match_wins_within_a_catalog(self):
        host = Host.from_crossmatches(
            {
                "NED": [
                    {"distance_arcsec": 3.0, "z": 0.1},
                    {"distance_arcsec": 0.4, "z": 0.2},
                ]
            }
        )
        self.assertEqual(host.offset, 0.4)
        self.assertEqual(host.photz, 0.2)

    def test_redshift_origin_without_z_tech(self):
        host = Host.from_crossmatches({"NED": [{"distance_arcsec": 0.5, "z": 0.1}]})
        self.assertEqual(host.photz, 0.1)
        self.assertIsNone(host.redshift)
        self.assertEqual(host.redshift_origin, "NED")

    def test_lower_catalog_used_when_higher_is_empty(self):
        host = Host.from_crossmatches(
            {
                "NED": [],
                "PS1_DR2": [{"distance_arcsec": 4.0}],
            }
        )
        self.assertEqual(host.origin, "PS1_DR2")

    def test_match_without_offset_ranked_last(self):
        host = Host.from_crossmatches(
            {"NED": [{"z": 0.1}, {"distance_arcsec": 4.0, "z": 0.2}]}
        )
        self.assertEqual(host.offset, 4.0)
        self.assertEqual(host.photz, 0.2)

    def test_unknown_catalogs_ignored(self):
        self.assertIsNone(
            Host.from_crossmatches({"milliquas_v8": [{"distance_arcsec": 1.0}]})
        )

    def test_missing_position_left_none(self):
        host = Host.from_crossmatches({"NED": [{"distance_arcsec": 1.0}]})
        self.assertIsNone(host.ra)
        self.assertIsNone(host.dec)
        self.assertEqual(host.offset, 1.0)


class TestHostGalacticRejection(unittest.TestCase):
    """
    Tests for dropping distant galactic matches in Host.from_crossmatches
    """

    def test_distant_galactic_dropped(self):
        self.assertIsNone(
            Host.from_crossmatches(
                {"NED": [{"distance_arcsec": 2.5, "z": 0.0, "z_tech": "SPEC"}]}
            )
        )

    def test_distant_negative_redshift_dropped(self):
        self.assertIsNone(
            Host.from_crossmatches(
                {"NED": [{"distance_arcsec": 2.5, "z": -0.001, "z_tech": "SPEC"}]}
            )
        )

    def test_close_galactic_kept(self):
        host = Host.from_crossmatches(
            {"NED": [{"distance_arcsec": 0.3, "z": 0.0, "z_tech": "SPEC"}]}
        )
        self.assertEqual(host.origin, "NED")
        self.assertEqual(host.offset, 0.3)
        self.assertEqual(host.redshift, 0.0)

    def test_galactic_kept_inside_the_floor(self):
        host = Host.from_crossmatches(
            {
                "NED": [
                    {
                        "distance_arcsec": MIN_HOST_OFFSET - 0.01,
                        "z": 0.0,
                        "z_tech": "SPEC",
                    }
                ]
            }
        )
        self.assertIsNotNone(host)

    def test_galactic_dropped_outside_the_floor(self):
        self.assertIsNone(
            Host.from_crossmatches(
                {
                    "NED": [
                        {
                            "distance_arcsec": MIN_HOST_OFFSET + 0.01,
                            "z": 0.0,
                            "z_tech": "SPEC",
                        }
                    ]
                }
            )
        )

    def test_distant_galaxy_kept(self):
        host = Host.from_crossmatches(
            {"NED": [{"distance_arcsec": 9.0, "z": 0.05, "z_tech": "SPEC"}]}
        )
        self.assertEqual(host.offset, 9.0)

    def test_distant_match_without_redshift_kept(self):
        host = Host.from_crossmatches({"PS1_DR2": [{"distance_arcsec": 9.0}]})
        self.assertEqual(host.offset, 9.0)

    def test_catalog_passed_over_when_all_matches_dropped(self):
        # NED offers only a distant galactic match, so DESI_DR1 is used
        host = Host.from_crossmatches(
            {
                "NED": [{"distance_arcsec": 1.8, "z": 0.0, "z_tech": "SPEC"}],
                "DESI_DR1": [{"distance_arcsec": 2.2, "z": 0.06, "z_tech": "SPEC"}],
            }
        )
        self.assertEqual(host.origin, "DESI_DR1")

    def test_distant_galactic_dropped_in_favour_of_nearer_match(self):
        host = Host.from_crossmatches(
            {
                "NED": [
                    {"distance_arcsec": 1.8, "z": 0.0, "z_tech": "SPEC"},
                    {"distance_arcsec": 3.0, "z": 0.06, "z_tech": "SPEC"},
                ]
            }
        )
        self.assertEqual(host.offset, 3.0)
        self.assertEqual(host.redshift, 0.06)


class TestGalacticViability(unittest.TestCase):
    """
    Tests that an unphysical redshift is only a host within the floor
    """

    def test_zero_redshift_only_counts_within_the_floor(self):
        self.assertTrue(is_viable_host({"distance_arcsec": 0.5}, 0.0))
        self.assertFalse(is_viable_host({"distance_arcsec": 1.5}, 0.0))

    def test_negative_redshift_only_counts_within_the_floor(self):
        self.assertTrue(is_viable_host({"distance_arcsec": 0.5}, -0.0005))
        self.assertFalse(is_viable_host({"distance_arcsec": 1.5}, -0.0005))

    def test_a_foreground_redshift_reaches_further(self):
        self.assertTrue(is_viable_host({"distance_arcsec": 1.5}, 0.0005))

    def test_missing_redshift_is_not_galactic(self):
        self.assertTrue(is_viable_host({"distance_arcsec": 1.5}, None))


class TestGetOffset(unittest.TestCase):
    """
    Tests for get_offset
    """

    def test_reads_distance_arcsec(self):
        self.assertEqual(get_offset({"distance_arcsec": 1.5}), 1.5)

    def test_infinite_when_absent(self):
        self.assertEqual(get_offset({}), float("inf"))
        self.assertEqual(get_offset({"distance_arcsec": None}), float("inf"))


class TestHostFlatDict(unittest.TestCase):
    """
    Tests for Host.to_flat_dict / from_flat_dict
    """

    def test_roundtrip(self):
        host = Host(
            ra=150.0,
            dec=20.0,
            offset=1.2,
            origin="PS1",
            redshift=0.1,
            redshift_error=0.01,
            redshift_origin="PS1_phot",
        )
        self.assertEqual(Host.from_flat_dict(host.to_flat_dict()), host)

    def test_keys_are_prefixed(self):
        flat = Host(ra=150.0, origin="PS1").to_flat_dict()
        self.assertEqual(flat["host_ra"], 150.0)
        self.assertEqual(flat["host_origin"], "PS1")
        self.assertIn("host_dec", flat)

    def test_empty_host_reads_back_as_none(self):
        self.assertIsNone(Host.from_flat_dict(Host().to_flat_dict()))

    def test_ignores_unprefixed_and_unknown_keys(self):
        host = Host.from_flat_dict({"ra": 1.0, "host_ra": 150.0, "host_nonsense": "x"})
        self.assertEqual(host.ra, 150.0)


class TestHostOffsetLimits(unittest.TestCase):
    """
    Tests for the separation limits in is_viable_host
    """

    def test_closest_matches_always_count(self):
        match = {"distance_arcsec": 0.5, "distance_kpc": 500.0}
        self.assertTrue(is_viable_host(match, 0.0002))

    def test_distant_foreground_match_dropped(self):
        self.assertFalse(is_viable_host({"distance_arcsec": 12.0}, 0.0002))

    def test_nearby_foreground_match_kept(self):
        match = {"distance_arcsec": MAX_HOST_OFFSET - 0.1}
        self.assertTrue(is_viable_host(match, 0.0002))

    def test_galaxy_beyond_max_projected_separation_dropped(self):
        offset = 1.1 * MAX_HOST_DIST_KPC / get_kpc_per_arcsec(0.5)
        self.assertFalse(is_viable_host({"distance_arcsec": offset}, 0.5))

    def test_galaxy_within_max_projected_separation_kept(self):
        offset = 0.9 * MAX_HOST_DIST_KPC / get_kpc_per_arcsec(0.5)
        self.assertTrue(is_viable_host({"distance_arcsec": offset}, 0.5))

    def test_distant_galaxy_kept_at_low_redshift(self):
        # 9 arcseconds is under 10 kpc at this redshift
        self.assertTrue(is_viable_host({"distance_arcsec": 9.0}, 0.05))

    def test_same_offset_cut_at_high_redshift(self):
        # the same offset is far further at a higher redshift
        self.assertFalse(is_viable_host({"distance_arcsec": 9.0}, 0.5))

    def test_match_without_redshift_kept(self):
        self.assertTrue(is_viable_host({"distance_arcsec": 9.0}, None))

    def test_catalog_projected_separation_not_used(self):
        # the catalogs give a linear approximation, so the offset is converted
        match = {"distance_arcsec": 1.5, "distance_kpc": 500.0}
        self.assertTrue(is_viable_host(match, 0.5))

    def test_distant_foreground_match_passed_over(self):
        host = Host.from_crossmatches(
            {
                "DESI_DR1": [{"distance_arcsec": 25.0, "z": 0.0002}],
                "PS1_DR2": [{"distance_arcsec": 0.3}],
            }
        )
        self.assertEqual(host.origin, "PS1_DR2")
        self.assertEqual(host.offset, 0.3)

    def test_floor_is_below_the_foreground_limit(self):
        self.assertLessEqual(MIN_HOST_OFFSET, MAX_HOST_OFFSET)


class TestHostRedshift(unittest.TestCase):
    """
    Tests for reading the redshift of a crossmatch and its uncertainty
    """

    def test_photometric_redshift_fills_photz_alone(self):
        match = {"z": 0.1, "z_unc": 0.002, "z_tech": "PHOT"}
        self.assertEqual(
            get_redshift(match, "NED"),
            {"photz": 0.1, "photz_error": 0.002, "redshift_origin": "NED_PHOT"},
        )

    def test_spectroscopic_redshift_fills_both(self):
        match = {"z": 0.1, "zerr": 0.003}
        self.assertEqual(
            get_redshift(match, "DESI_DR1"),
            {
                "photz": 0.1,
                "photz_error": 0.003,
                "redshift_origin": "DESI_DR1_SPEC",
                "redshift": 0.1,
                "redshift_error": 0.003,
            },
        )

    def test_lsdr10_spec_preferred_over_photz(self):
        match = {"z_spec": 0.12, "z_phot_median": 0.3, "z_phot_std": 0.01}
        fields = get_redshift(match, "LSDR10")
        self.assertEqual(fields["redshift"], 0.12)
        self.assertEqual(fields["photz"], 0.12)
        self.assertEqual(fields["redshift_origin"], "LSDR10_SPEC")

    def test_lsdr10_photz_used_when_precise(self):
        match = {"z_spec": NULL_REDSHIFT, "z_phot_median": 0.3, "z_phot_std": 0.01}
        fields = get_redshift(match, "LSDR10")
        self.assertEqual(fields["photz"], 0.3)
        self.assertEqual(fields["photz_error"], 0.01)
        self.assertNotIn("redshift", fields)
        self.assertEqual(fields["redshift_origin"], "LSDR10_PHOT")

    def test_lsdr9_read_like_lsdr10(self):
        match = {"z_spec": NULL_REDSHIFT, "z_phot_median": 0.3, "z_phot_std": 0.01}
        fields = get_redshift(match, "LSDR9")
        self.assertEqual(fields["photz"], 0.3)
        self.assertEqual(fields["redshift_origin"], "LSDR9_PHOT")

    def test_lsdr10_photz_dropped_when_imprecise(self):
        match = {"z_spec": NULL_REDSHIFT, "z_phot_median": 0.3, "z_phot_std": 0.2}
        self.assertEqual(get_redshift(match, "LSDR10"), {})

    def test_null_redshifts_masked(self):
        match = {"z_spec": NULL_REDSHIFT, "z_phot_median": NULL_REDSHIFT}
        self.assertEqual(get_redshift(match, "LSDR10"), {})

    def test_ps1_strm_photz_used(self):
        match = {"strm_z_phot": 0.4, "strm_z_phot_err": 0.01}
        fields = get_redshift(match, "PS1_DR2")
        self.assertEqual(fields["photz"], 0.4)
        self.assertNotIn("redshift", fields)
        self.assertEqual(fields["redshift_origin"], "PS1_DR2_PHOT")

    def test_ps1_strm_photz_dropped_when_imprecise(self):
        match = {"strm_z_phot": 0.4, "strm_z_phot_err": 0.3}
        self.assertEqual(get_redshift(match, "PS1_DR2"), {})

    def test_catalog_without_a_redshift_gives_nothing(self):
        match = {"z": 0.1, "zerr": 0.003}
        self.assertEqual(get_redshift(match, "Gaia_DR3"), {})

    def test_unlabelled_redshift_fills_photz_alone(self):
        fields = get_redshift({"z": 0.1}, "NED")
        self.assertEqual(fields["photz"], 0.1)
        self.assertIsNone(fields["photz_error"])
        self.assertNotIn("redshift", fields)

    def test_host_takes_desi_uncertainty(self):
        host = Host.from_crossmatches(
            {"DESI_DR1": [{"distance_arcsec": 0.3, "z": 0.1, "zerr": 0.004}]}
        )
        self.assertEqual(host.redshift, 0.1)
        self.assertEqual(host.redshift_error, 0.004)


class TestHostRedshiftFill(unittest.TestCase):
    """
    Tests for filling the host redshift from every catalog in turn
    """

    def test_spec_in_lower_catalog_beats_photz_in_higher(self):
        host = Host.from_crossmatches(
            {
                "NED": [{"distance_arcsec": 0.4, "z": 0.3, "z_tech": "PHOT"}],
                "DESI_DR1": [{"distance_arcsec": 0.6, "z": 0.25, "zerr": 0.001}],
            }
        )
        # NED gives the position, DESI_DR1 the spectroscopic redshift
        self.assertEqual(host.origin, "NED")
        self.assertEqual(host.offset, 0.4)
        self.assertEqual(host.redshift, 0.25)
        self.assertEqual(host.photz, 0.25)
        self.assertEqual(host.redshift_origin, "DESI_DR1_SPEC")

    def test_photz_used_when_no_catalog_has_a_spec(self):
        host = Host.from_crossmatches(
            {
                "NED": [
                    {
                        "distance_arcsec": 0.4,
                        "z": 0.3,
                        "z_unc": 0.01,
                        "z_tech": "PHOT",
                    }
                ],
                "PS1_DR2": [
                    {
                        "distance_arcsec": 0.6,
                        "strm_z_phot": 0.2,
                        "strm_z_phot_err": 0.01,
                    }
                ],
            }
        )
        self.assertIsNone(host.redshift)
        self.assertEqual(host.photz, 0.3)
        self.assertEqual(host.redshift_origin, "NED_PHOT")

    def test_no_redshift_in_any_catalog(self):
        host = Host.from_crossmatches({"PS1_DR2": [{"distance_arcsec": 0.4}]})
        self.assertEqual(host.offset, 0.4)
        self.assertIsNone(host.redshift)
        self.assertIsNone(host.photz)
        self.assertIsNone(host.redshift_origin)


class TestNEDPhotzGate(unittest.TestCase):
    """
    Tests that a NED photometric redshift meets the same quality cut
    """

    def test_ned_photz_without_an_uncertainty_is_dropped(self):
        self.assertEqual(
            get_redshift({"z": 0.3, "z_tech": "PHOT"}, "NED"),
            {},
        )

    def test_ned_photz_with_a_wide_uncertainty_is_dropped(self):
        self.assertEqual(
            get_redshift({"z": 0.3, "z_unc": 0.2, "z_tech": "PHOT"}, "NED"),
            {},
        )

    def test_ned_photz_with_a_tight_uncertainty_is_kept(self):
        fields = get_redshift({"z": 0.3, "z_unc": 0.01, "z_tech": "PHOT"}, "NED")
        self.assertEqual(fields["photz"], 0.3)
        self.assertEqual(fields["redshift_origin"], "NED_PHOT")

    def test_a_spectroscopic_ned_redshift_needs_no_uncertainty(self):
        fields = get_redshift({"z": 0.3, "z_tech": "SPEC"}, "NED")
        self.assertEqual(fields["redshift"], 0.3)
        self.assertIsNone(fields["redshift_error"])

    def test_an_unlabelled_ned_redshift_is_untouched(self):
        fields = get_redshift({"z": 0.3}, "NED")
        self.assertEqual(fields["photz"], 0.3)
        self.assertEqual(fields["redshift_origin"], "NED")

    def test_ned_of_unknown_kind_is_untouched(self):
        fields = get_redshift({"z": 0.3, "z_tech": "UNKN"}, "NED")
        self.assertEqual(fields["photz"], 0.3)
        self.assertEqual(fields["redshift_origin"], "NED_UNKN")

    def test_the_ned_photz_gate_falls_back_to_another_catalog(self):
        host = Host.from_crossmatches(
            {
                "NED": [{"distance_arcsec": 0.4, "z": 0.3, "z_tech": "PHOT"}],
                "PS1_DR2": [
                    {
                        "distance_arcsec": 0.6,
                        "strm_z_phot": 0.2,
                        "strm_z_phot_err": 0.01,
                    }
                ],
            }
        )
        self.assertEqual(host.photz, 0.2)
        self.assertEqual(host.redshift_origin, "PS1_DR2_PHOT")


class TestHostRanking(unittest.TestCase):
    """
    Tests for ranking host candidates by projected separation
    """

    def test_match_within_the_floor_wins(self):
        # the near match has no redshift, the far one a very nearby galaxy
        host = Host.from_crossmatches(
            {
                "LSDR10": [
                    {"distance_arcsec": 0.2},
                    {"distance_arcsec": 3.0, "z_spec": 0.002},
                ]
            }
        )
        self.assertEqual(host.offset, 0.2)

    def test_nearby_galaxy_at_a_wide_angle_wins(self):
        # 28" at z=0.0033 is a smaller separation than 9" at z=0.021
        host = Host.from_crossmatches(
            {
                "NED": [
                    {"distance_arcsec": 9.0, "z": 0.021, "z_tech": "PHOT"},
                    {"distance_arcsec": 28.0, "z": 0.0033, "z_tech": "SPEC"},
                ]
            }
        )
        self.assertEqual(host.offset, 28.0)
        self.assertEqual(host.redshift, 0.0033)

    def test_floor_beats_a_smaller_projected_separation(self):
        beyond_floor, _ = get_host_rank({"distance_arcsec": 2.0}, None)
        within_floor, _ = get_host_rank({"distance_arcsec": 0.5}, None)
        self.assertTrue(beyond_floor)
        self.assertFalse(within_floor)


if __name__ == "__main__":
    unittest.main()
