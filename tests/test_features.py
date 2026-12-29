import unittest

from sayyad.explain import explain, rules_score, verdict
from sayyad.features import (
    FEATURE_NAMES,
    canonical_host,
    extract_features,
    feature_vector,
    model_feature_vector,
)


class TestFeatures(unittest.TestCase):
    def test_clean_url(self):
        f = extract_features("https://www.example.com/about")
        self.assertEqual(f["has_https"], 1)
        self.assertEqual(f["has_ip_host"], 0)
        self.assertEqual(f["has_at_sign"], 0)
        self.assertEqual(f["num_subdomains"], 1)
        self.assertEqual(f["suspicious_tld"], 0)
        self.assertLess(rules_score(f), 0.4)

    def test_ip_host_url(self):
        f = extract_features("http://192.168.10.5/login/verify")
        self.assertEqual(f["has_ip_host"], 1)
        self.assertEqual(f["num_subdomains"], 0)
        self.assertGreaterEqual(f["keyword_count"], 2)
        reasons = explain("http://192.168.10.5/login/verify", f)
        self.assertTrue(any("IP address" in r for r in reasons))

    def test_at_sign_trick(self):
        # Everything before '@' is userinfo; the real host follows it.
        f = extract_features("https://www.paypal.com@evil-example.xyz/login")
        self.assertEqual(f["has_at_sign"], 1)
        self.assertEqual(f["suspicious_tld"], 1)
        self.assertGreaterEqual(rules_score(f), 0.4)

    def test_long_url_with_stacked_subdomains(self):
        url = ("http://secure-login.verify-account.update.example-phish.top/"
               "signin/confirm/password?session=abc123&redirect=home")
        f = extract_features(url)
        self.assertGreater(f["url_length"], 75)
        self.assertGreaterEqual(f["num_subdomains"], 3)
        self.assertEqual(f["keyword_in_host"], 1)
        self.assertEqual(verdict(rules_score(f)), "phishing")

    def test_brand_in_subdomain(self):
        f = extract_features("https://paypal.secure-check.example.com/")
        self.assertEqual(f["brand_in_host"], 1)

    def test_brand_own_domain_is_not_flagged(self):
        f = extract_features("https://www.paypal.com/signin")
        self.assertEqual(f["brand_in_host"], 0)

    def test_missing_scheme(self):
        f = extract_features("example.com/login")
        self.assertEqual(f["scheme_missing"], 1)
        self.assertEqual(f["host_length"], len("example.com"))

    def test_punycode_and_port(self):
        f = extract_features("http://xn--paypl-7na.example.com:8080/")
        self.assertEqual(f["has_punycode"], 1)
        self.assertEqual(f["has_port"], 1)

    def test_vector_matches_feature_order(self):
        url = "https://www.example.com/a?b=1"
        vector = feature_vector(url)
        feats = extract_features(url)
        self.assertEqual(len(vector), len(FEATURE_NAMES))
        self.assertEqual(vector, [feats[name] for name in FEATURE_NAMES])

    def test_model_vector_ignores_scheme_www_and_path(self):
        # Dataset-collection artifacts must not change the model input:
        # a deep link and the bare homepage are the same host.
        bare = model_feature_vector("http://example.com")
        deep = model_feature_vector("https://www.example.com/login?next=/home")
        self.assertEqual(bare, deep)

    def test_canonical_host_strips_www(self):
        self.assertEqual(canonical_host("https://www.example.co.uk/a"),
                         "example.co.uk")
        self.assertEqual(canonical_host("https://login.example.com/"),
                         "login.example.com")

    def test_clean_url_reasons_are_reassuring(self):
        url = "https://www.wikipedia.org/wiki/Phishing"
        reasons = explain(url, extract_features(url))
        self.assertEqual(len(reasons), 1)
        self.assertIn("No obvious", reasons[0])


if __name__ == "__main__":
    unittest.main()
