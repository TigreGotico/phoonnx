import unittest

import text2spoken

import phoonnx.util as util


class TestUtil(unittest.TestCase):

    def test_log_is_reachable_through_util(self):
        from phoonnx.log import LOG
        self.assertIs(util.LOG, LOG)

    def test_lang_identity_helpers(self):
        self.assertEqual(util.normalize_lang("cy"), "cy-GB")
        self.assertEqual(util.match_lang("pt-BR", ["pt-PT", "en-US"]), ("pt-PT", 5))

    def test_normalization_names_are_gone(self):
        for name in ("normalize", "CONTRACTIONS", "UNITS", "_normalize_units"):
            with self.subTest(name=name):
                self.assertFalse(hasattr(util, name))


class TestNormalization(unittest.TestCase):

    def test_phonemizer_reads_an_iso_date_as_year_month_day(self):
        from phoonnx.config import PhonemeType, get_phonemizer
        out = get_phonemizer(PhonemeType.ESPEAK).normalizer("the date is 2026-12-03", "en-US")
        self.assertIn("December", out)
        self.assertNotIn("March", out)

    def test_portuguese_millilitre_in_lower_case(self):
        self.assertEqual(text2spoken.normalize("Junte 50 ml de azeite.", "pt-PT"),
                         "Junte cinquenta mililitros de azeite.")


if __name__ == "__main__":
    unittest.main()
