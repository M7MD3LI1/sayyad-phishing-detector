"""Lexical feature extraction from a raw URL string.

Everything in this module works on the URL text alone: no network
requests, no DNS lookups, no page fetching. That is a deliberate design
decision -- the exact same features can be computed at training time
(from the dataset's URL column) and at serving time (from a URL a user
pastes into the API), so there is no train/serve skew.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from urllib.parse import urlsplit

# TLDs that show up disproportionately in throwaway phishing kits because
# registration is free or nearly free. Presence is a weak signal on its
# own; the model weighs it against everything else.
SUSPICIOUS_TLDS = {
    "zip", "mov", "xyz", "top", "click", "link", "work", "live",
    "online", "site", "website", "space", "fun", "icu", "buzz",
    "gq", "tk", "ml", "cf", "ga", "pw", "su", "rest", "fit",
}

# Words phishing pages use to manufacture urgency or imitate a login flow.
SUSPICIOUS_KEYWORDS = (
    "login", "log-in", "signin", "sign-in", "verify", "verification",
    "secure", "security", "account", "update", "confirm", "password",
    "credential", "banking", "wallet", "recover", "unlock", "suspended",
    "validate", "authenticate", "webscr", "ebayisapi",
)

# Brand names that are suspicious when they appear in a subdomain or path
# of a domain that is not the brand's own (e.g. paypal.evil-example.com).
BRAND_KEYWORDS = (
    "paypal", "apple", "microsoft", "amazon", "google", "facebook",
    "instagram", "netflix", "bank", "chase", "wellsfargo", "binance",
    "coinbase", "outlook", "office365", "whatsapp",
)

FEATURE_NAMES = [
    "url_length",
    "host_length",
    "path_length",
    "query_length",
    "num_dots_host",
    "num_hyphens_host",
    "num_hyphens_url",
    "num_digits_url",
    "digit_ratio_url",
    "num_subdomains",
    "has_ip_host",
    "has_at_sign",
    "has_https",
    "scheme_missing",
    "tld_length",
    "suspicious_tld",
    "num_path_segments",
    "num_query_params",
    "num_special_chars",
    "special_char_ratio",
    "entropy_host",
    "entropy_url",
    "longest_token_length",
    "num_underscores",
    "has_port",
    "has_punycode",
    "keyword_count",
    "keyword_in_host",
    "brand_in_host",
    "brand_in_path",
    "has_double_slash_path",
    "num_percent_encoded",
    "vowel_ratio_host",
    "host_digits",
    "host_digit_ratio",
    "host_underscores",
]


def _entropy(text: str) -> float:
    """Shannon entropy of a string, in bits per character."""
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def parse_url(url: str):
    """Split a URL, tolerating a missing scheme (``example.com/login``)."""
    raw = (url or "").strip()
    scheme_missing = "://" not in raw
    candidate = raw if not scheme_missing else "http://" + raw
    parts = urlsplit(candidate)
    host = (parts.hostname or "").lower()
    return raw, parts, host, scheme_missing


def extract_features(url: str) -> dict:
    """Return the ordered feature dict for one URL (see FEATURE_NAMES)."""
    raw, parts, host, scheme_missing = parse_url(url)
    lower = raw.lower()
    path = parts.path or ""
    query = parts.query or ""
    labels = [p for p in host.split(".") if p]
    tld = labels[-1] if labels else ""
    is_ip = _is_ip(host)

    # Subdomains = labels beyond the registrable domain (last two labels).
    # This is an approximation (it treats co.uk as one label too many),
    # but it is consistent between training and serving, which is what
    # matters for the model.
    num_subdomains = 0 if is_ip else max(0, len(labels) - 2)

    special = sum(1 for ch in raw if not ch.isalnum())
    digits = sum(1 for ch in raw if ch.isdigit())
    tokens = re.split(r"[^a-z0-9]+", lower)
    vowels = sum(1 for ch in host if ch in "aeiou")
    host_letters = sum(1 for ch in host if ch.isalpha())

    features = {
        "url_length": len(raw),
        "host_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "num_dots_host": host.count("."),
        "num_hyphens_host": host.count("-"),
        "num_hyphens_url": raw.count("-"),
        "num_digits_url": digits,
        "digit_ratio_url": digits / len(raw) if raw else 0.0,
        "num_subdomains": num_subdomains,
        "has_ip_host": int(is_ip),
        "has_at_sign": int("@" in raw.split("://", 1)[-1].split("/", 1)[0]),
        "has_https": int(parts.scheme.lower() == "https" and not scheme_missing),
        "scheme_missing": int(scheme_missing),
        "tld_length": len(tld),
        "suspicious_tld": int(tld in SUSPICIOUS_TLDS),
        "num_path_segments": len([s for s in path.split("/") if s]),
        "num_query_params": len([q for q in query.split("&") if q]) if query else 0,
        "num_special_chars": special,
        "special_char_ratio": special / len(raw) if raw else 0.0,
        "entropy_host": round(_entropy(host), 4),
        "entropy_url": round(_entropy(raw), 4),
        "longest_token_length": max((len(t) for t in tokens), default=0),
        "num_underscores": raw.count("_"),
        "has_port": int(parts.port is not None) if _safe_port(parts) else 0,
        "has_punycode": int("xn--" in host),
        "keyword_count": sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower),
        "keyword_in_host": int(any(kw in host for kw in SUSPICIOUS_KEYWORDS)),
        "brand_in_host": int(
            any(b in host for b in BRAND_KEYWORDS)
            and not any(host == f"{b}.com" or host.endswith(f".{b}.com")
                        for b in BRAND_KEYWORDS)
        ),
        "brand_in_path": int(any(b in path.lower() for b in BRAND_KEYWORDS)),
        "has_double_slash_path": int("//" in path),
        "num_percent_encoded": raw.count("%"),
        "vowel_ratio_host": round(vowels / host_letters, 4) if host_letters else 0.0,
        "host_digits": sum(1 for ch in host if ch.isdigit()),
        "host_digit_ratio": round(
            sum(1 for ch in host if ch.isdigit()) / len(host), 4) if host else 0.0,
        "host_underscores": host.count("_"),
    }
    # Guarantee a stable order for vectorisation.
    return {name: features[name] for name in FEATURE_NAMES}


def _safe_port(parts) -> bool:
    try:
        return parts.port is not None
    except ValueError:  # malformed port in the URL text
        return False


def feature_vector(url: str) -> list:
    """Features as a plain list, in FEATURE_NAMES order."""
    feats = extract_features(url)
    return [feats[name] for name in FEATURE_NAMES]


# Features the model is trained on. This is deliberately a subset of
# FEATURE_NAMES, computed on the canonical host (see model_features).
# In the PhiUSIIL dataset every legitimate URL is an https://www.<domain>
# homepage with no path, while phishing URLs are collected in full --
# so scheme, "www.", path and query features encode how the dataset was
# collected, not what phishing looks like. A model using them scores
# ~99.6% on the held-out split yet flags https://github.com/login as
# phishing with near-certainty. Excluding them costs headline accuracy
# and buys a model that behaves sensibly on real deep links. The full
# feature set is still extracted for explanations and the rules-only
# fallback, where path/keyword signals are useful and transparent.
MODEL_FEATURES = [
    "host_length",
    "num_dots_host",
    "num_hyphens_host",
    "num_subdomains",
    "has_ip_host",
    "has_at_sign",
    "tld_length",
    "suspicious_tld",
    "entropy_host",
    "has_port",
    "has_punycode",
    "keyword_in_host",
    "brand_in_host",
    "vowel_ratio_host",
    "host_digits",
    "host_digit_ratio",
    "host_underscores",
]


def canonical_host(url: str) -> str:
    """Host with a leading ``www.`` removed (a collection artifact)."""
    _, _, host, _ = parse_url(url)
    return host[4:] if host.startswith("www.") else host


def model_features(url: str) -> dict:
    """Model input for one URL: host features on the canonical host.

    Scheme, path and query are ignored on purpose (see MODEL_FEATURES),
    so ``https://www.example.com/login?x=1`` and ``http://example.com``
    produce the same vector. ``has_at_sign`` and ``has_port`` still come
    from the raw URL, as they describe the host portion of it.
    """
    host = canonical_host(url)
    raw_features = extract_features(url)
    host_features = extract_features("https://" + host) if host else extract_features(url)
    result = {name: host_features[name] for name in MODEL_FEATURES}
    result["has_at_sign"] = raw_features["has_at_sign"]
    result["has_port"] = raw_features["has_port"]
    return result


def model_feature_vector(url: str) -> list:
    feats = model_features(url)
    return [feats[name] for name in MODEL_FEATURES]
