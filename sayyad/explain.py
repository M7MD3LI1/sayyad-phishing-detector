"""Human-readable explanations and a rules-only fallback score.

The model returns a probability; people need reasons. ``explain`` turns
the extracted features into short statements a non-specialist can act
on. ``rules_score`` is a transparent weighted heuristic used only when
no trained model artifact is present, so the API and CLI still work for
a quick demo before training. It is labelled as rules-only everywhere
it is used -- it is not the model.
"""

from __future__ import annotations


def explain(url: str, features: dict) -> list:
    """Return a list of reason strings for the suspicious signals found."""
    reasons = []
    f = features

    if f["has_ip_host"]:
        reasons.append(
            "The host is a raw IP address instead of a domain name, a "
            "common trick to avoid registering (and losing) a domain."
        )
    if f["has_at_sign"]:
        reasons.append(
            "The URL contains an '@' before the host, so everything "
            "before it is decorative -- the browser goes to the part after it."
        )
    if f["brand_in_host"]:
        reasons.append(
            "A well-known brand name appears in the host, but the domain "
            "is not that brand's own domain."
        )
    if f["brand_in_path"]:
        reasons.append("A well-known brand name appears in the URL path.")
    if f["keyword_in_host"] or f["keyword_count"] >= 2:
        reasons.append(
            "The URL uses urgency/login wording (such as 'verify', "
            "'secure' or 'account') typical of credential-harvesting pages."
        )
    if f["num_subdomains"] >= 3:
        reasons.append(
            f"The host has {f['num_subdomains']} subdomains; stacking "
            "subdomains is used to bury the real domain out of sight."
        )
    if f["url_length"] > 75:
        reasons.append(
            f"The URL is unusually long ({f['url_length']} characters), "
            "which can hide the real destination."
        )
    if f["num_hyphens_host"] >= 3:
        reasons.append(
            f"The host contains {f['num_hyphens_host']} hyphens, often "
            "used to imitate a legitimate name (e.g. secure-login-verify)."
        )
    if f["suspicious_tld"]:
        reasons.append(
            "The top-level domain is one frequently abused for free or "
            "throwaway phishing registrations."
        )
    if not f["has_https"] and not f["scheme_missing"]:
        reasons.append("The link uses plain HTTP instead of HTTPS.")
    if f["has_punycode"]:
        reasons.append(
            "The host is punycode (xn--...), which can render as a "
            "look-alike of a legitimate domain in some browsers."
        )
    if f["has_port"]:
        reasons.append("The URL specifies a non-standard port.")
    if f["has_double_slash_path"]:
        reasons.append("The path contains a double slash, sometimes used to confuse parsers.")
    if f["num_percent_encoded"] >= 3:
        reasons.append("The URL is heavily percent-encoded, obscuring its real content.")
    if f["entropy_host"] > 4.0 and f["host_length"] > 15:
        reasons.append(
            "The host name looks randomly generated (high character "
            "entropy), as with algorithmically generated domains."
        )
    if f["digit_ratio_url"] > 0.25:
        reasons.append("A large share of the URL is digits, which is unusual for a real site.")

    if not reasons:
        reasons.append(
            "No obvious lexical red flags: normal length, a plain domain "
            "host, and no login/urgency wording in the URL."
        )
    return reasons


# Weights for the fallback heuristic. Each entry: (feature, test, weight).
# The score is the clipped sum, in [0, 1]. These weights were chosen by
# hand to rank the classic tricks highest; they are not fitted to data.
_RULES = [
    ("has_ip_host", lambda v: v == 1, 0.35),
    ("has_at_sign", lambda v: v == 1, 0.30),
    ("brand_in_host", lambda v: v == 1, 0.30),
    ("has_punycode", lambda v: v == 1, 0.20),
    ("keyword_in_host", lambda v: v == 1, 0.15),
    ("suspicious_tld", lambda v: v == 1, 0.15),
    ("num_subdomains", lambda v: v >= 3, 0.15),
    ("url_length", lambda v: v > 75, 0.10),
    ("num_hyphens_host", lambda v: v >= 3, 0.10),
    ("keyword_count", lambda v: v >= 2, 0.10),
    ("has_https", lambda v: v == 0, 0.05),
    ("has_port", lambda v: v == 1, 0.05),
    ("brand_in_path", lambda v: v == 1, 0.05),
]


def rules_score(features: dict) -> float:
    """Transparent heuristic score in [0, 1]. Fallback only, not the model."""
    score = sum(w for name, test, w in _RULES if test(features[name]))
    return round(min(1.0, score), 4)


def verdict(probability: float) -> str:
    if probability >= 0.70:
        return "phishing"
    if probability >= 0.40:
        return "suspicious"
    return "legitimate"
