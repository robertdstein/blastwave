"""
Tests for the Host model
"""

# pylint: disable=missing-function-docstring

import unittest

from blastwave.models import Host


class TestHostFromCrossmatches(unittest.TestCase):
    """
    Tests for Host.from_crossmatches
    """

    def test_none_when_no_crossmatches(self):
        self.assertIsNone(Host.from_crossmatches(None))
        self.assertIsNone(Host.from_crossmatches({}))

    def test_none_when_all_catalogs_empty(self):
        self.assertIsNone(Host.from_crossmatches({"NED": [], "LSPSC": []}))

    def test_position_and_offset_recorded(self):
        host = Host.from_crossmatches(
            {
                "LSPSC": [
                    {"ra": 150.001, "dec": 20.002, "distance_arcsec": 1.4},
                ]
            }
        )
        self.assertEqual(host.ra, 150.001)
        self.assertEqual(host.dec, 20.002)
        self.assertEqual(host.offset, 1.4)
        self.assertEqual(host.origin, "LSPSC")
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
                        "z_unc": 0.001,
                        "z_tech": "spec",
                    }
                ]
            }
        )
        self.assertEqual(host.redshift, 0.05)
        self.assertEqual(host.redshift_error, 0.001)
        self.assertEqual(host.redshift_origin, "DESI_DR1_spec")

    def test_catalog_preference_order(self):
        # NED is preferred over DESI_DR1
        host = Host.from_crossmatches(
            {
                "DESI_DR1": [{"distance_arcsec": 0.8}],
                "NED": [{"distance_arcsec": 2.0}],
            }
        )
        self.assertEqual(host.origin, "NED")
        self.assertEqual(host.offset, 2.0)

    def test_unknown_catalogs_ignored(self):
        self.assertIsNone(
            Host.from_crossmatches({"milliquas_v8": [{"distance_arcsec": 1.0}]})
        )

    def test_missing_position_left_none(self):
        host = Host.from_crossmatches({"NED": [{"distance_arcsec": 1.0}]})
        self.assertIsNone(host.ra)
        self.assertIsNone(host.dec)
        self.assertEqual(host.offset, 1.0)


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


if __name__ == "__main__":
    unittest.main()
