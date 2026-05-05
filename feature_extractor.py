"""
feature_extractor.py
--------------------
Extracts handcrafted security-relevant features from raw URLs.
Every feature is grounded in real phishing detection research.

Author: [Your Name]
Project: Phishing URL Detector
"""

import re
import math
from urllib.parse import urlparse


# ── Suspicious keyword lists ────────────────────────────────────────────────
PHISHING_KEYWORDS = [
    "login", "signin", "verify", "secure", "account", "update",
    "banking", "confirm", "validate", "auth", "paypal", "amazon",
    "apple", "microsoft", "google", "facebook", "netflix", "ebay",
    "urgent", "suspended", "locked", "alert", "warning", "limited"
]

SUSPICIOUS_TLDS = [
    ".xyz", ".top", ".club", ".tk", ".ml", ".ga", ".cf",
    ".gq", ".pw", ".work", ".click", ".link", ".online"
]


def shannon_entropy(s: str) -> float:
    """
    Calculates Shannon entropy of a string.
    High entropy → random-looking domain → likely phishing.
    Formula: H = -Σ p(x) * log2(p(x))
    """
    if not s:
        return 0.0
    freq = {}
    for ch in s:
        freq[ch] = freq.get(ch, 0) + 1
    length = len(s)
    return -sum((c / length) * math.log2(c / length) for c in freq.values())


def extract_features(url: str) -> dict:
    """
    Extracts 20 features from a URL string.

    Parameters
    ----------
    url : str
        Raw URL string (e.g. 'https://secure-paypal.xyz/login/verify')

    Returns
    -------
    dict
        Feature name → numeric value mapping.
    """
    features = {}

    # ── Parse URL structure ──────────────────────────────────────────────────
    try:
        parsed = urlparse(url if url.startswith("http") else "http://" + url)
        scheme   = parsed.scheme   or ""
        netloc   = parsed.netloc   or ""
        path     = parsed.path     or ""
        query    = parsed.query    or ""
        hostname = parsed.hostname or ""
    except Exception:
        # Malformed URL — return all-zero features
        return {k: 0 for k in _feature_names()}

    full_url = url.lower()

    # ── Feature 1: URL length ────────────────────────────────────────────────
    # Phishing URLs are often long to embed misleading text.
    features["url_length"] = len(url)

    # ── Feature 2: Hostname length ───────────────────────────────────────────
    features["hostname_length"] = len(hostname)

    # ── Feature 3: Path length ───────────────────────────────────────────────
    features["path_length"] = len(path)

    # ── Feature 4: Uses HTTPS ────────────────────────────────────────────────
    # Legitimate sites almost always use HTTPS.
    features["uses_https"] = 1 if scheme == "https" else 0

    # ── Feature 5: Has IP address instead of domain ──────────────────────────
    # e.g. http://192.168.1.1/login — classic phishing pattern.
    ip_pattern = re.compile(
        r"^(\d{1,3}\.){3}\d{1,3}$"
    )
    features["has_ip_address"] = 1 if ip_pattern.match(hostname) else 0

    # ── Feature 6: Count of dots in URL ─────────────────────────────────────
    # e.g. secure.paypal.verify.xyz.com → many dots
    features["dot_count"] = full_url.count(".")

    # ── Feature 7: Count of hyphens in hostname ──────────────────────────────
    # e.g. secure-paypal-login.xyz → hyphens are a phishing signal
    features["hyphen_count"] = hostname.count("-")

    # ── Feature 8: Count of @ symbols ───────────────────────────────────────
    # e.g. http://attacker.com@victim.com — browser uses part after @
    features["at_symbol_count"] = url.count("@")

    # ── Feature 9: Count of subdomains ──────────────────────────────────────
    # Multiple subdomains often used to embed legit-looking names
    parts = hostname.split(".")
    features["subdomain_count"] = max(0, len(parts) - 2)

    # ── Feature 10: Count of digits in hostname ──────────────────────────────
    # paypa1.com, g00gle.com → digit substitution
    features["digit_count_hostname"] = sum(c.isdigit() for c in hostname)

    # ── Feature 11: Has suspicious TLD ──────────────────────────────────────
    features["has_suspicious_tld"] = int(
        any(hostname.endswith(tld) for tld in SUSPICIOUS_TLDS)
    )

    # ── Feature 12: Phishing keyword count in URL ────────────────────────────
    features["phishing_keyword_count"] = sum(
        1 for kw in PHISHING_KEYWORDS if kw in full_url
    )

    # ── Feature 13: Has "redirect" or "url=" in query ────────────────────────
    # Open redirect attacks
    features["has_redirect_param"] = int(
        "redirect" in query.lower() or "url=" in query.lower()
    )

    # ── Feature 14: Count of query parameters ───────────────────────────────
    features["query_param_count"] = len(query.split("&")) if query else 0

    # ── Feature 15: Shannon entropy of hostname ──────────────────────────────
    # Random-looking domains are a strong phishing indicator
    features["hostname_entropy"] = round(shannon_entropy(hostname), 4)

    # ── Feature 16: Count of special characters in URL ───────────────────────
    features["special_char_count"] = sum(
        1 for c in url if c in "!#$%^&*()+=[]{}|;:',<>?\\"
    )

    # ── Feature 17: URL contains double slash after path start ───────────────
    features["has_double_slash"] = int("//" in path)

    # ── Feature 18: Hostname has brand name mismatch ─────────────────────────
    # Detects when a brand name appears in a non-brand domain
    # e.g. "paypal" in "secure-paypal.xyz" but TLD is not paypal.com
    brand_names = ["paypal", "amazon", "apple", "microsoft", "google",
                   "facebook", "netflix", "ebay", "chase", "wellsfargo"]
    brand_in_host = any(brand in hostname for brand in brand_names)
    is_real_brand = any(hostname == f"www.{brand}.com" or
                        hostname == f"{brand}.com"
                        for brand in brand_names)
    features["brand_impersonation"] = int(brand_in_host and not is_real_brand)

    # ── Feature 19: Path contains suspicious action words ────────────────────
    action_words = ["verify", "confirm", "validate", "suspended",
                    "locked", "update", "login", "signin"]
    features["suspicious_path_words"] = sum(
        1 for w in action_words if w in path.lower()
    )

    # ── Feature 20: URL length category ─────────────────────────────────────
    # Short (<54), Medium (54-75), Long (>75) — encoded numerically
    if len(url) < 54:
        features["url_length_category"] = 0  # short → more likely legit
    elif len(url) <= 75:
        features["url_length_category"] = 1  # medium
    else:
        features["url_length_category"] = 2  # long → more likely phishing

    return features


def _feature_names():
    """Returns ordered list of all feature names."""
    return [
        "url_length", "hostname_length", "path_length", "uses_https",
        "has_ip_address", "dot_count", "hyphen_count", "at_symbol_count",
        "subdomain_count", "digit_count_hostname", "has_suspicious_tld",
        "phishing_keyword_count", "has_redirect_param", "query_param_count",
        "hostname_entropy", "special_char_count", "has_double_slash",
        "brand_impersonation", "suspicious_path_words", "url_length_category"
    ]


def extract_feature_vector(url: str) -> list:
    """Returns features as an ordered list (for model input)."""
    feat_dict = extract_features(url)
    return [feat_dict[name] for name in _feature_names()]


def get_feature_names() -> list:
    """Public accessor for feature names (used by model training)."""
    return _feature_names()
