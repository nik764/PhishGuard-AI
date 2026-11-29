
from urllib.parse import urlsplit
import ipaddress


SUSPICIOUS_KEYWORDS = [
    "login", "signin", "verify", "verification",
    "secure", "account", "password", "update",
    "confirm", "billing", "wallet", "webscr",
    "recover", "authentication", "credential",
    "unlock", "suspended", "validate"
]

BRAND_KEYWORDS = [
    "paypal", "google", "microsoft", "apple",
    "amazon", "facebook", "instagram", "netflix",
    "ebay", "linkedin", "outlook", "office365",
    "dropbox", "dhl", "fedex", "adobe",
    "steam", "binance", "coinbase", "icloud",
    "chase", "wellsfargo"
]

KNOWN_HOSTING_SUFFIXES = [
    "pages.dev", "vercel.app", "blogspot.com",
    "netlify.app", "github.io", "web.app",
    "firebaseapp.com", "wixsite.com",
    "wordpress.com", "cloudfront.net"
]

MULTIPART_SUFFIXES = [
    "co.uk", "org.uk", "ac.uk",
    "com.au", "net.au", "org.au",
    "co.in", "firm.in", "net.in",
    "com.br", "com.cn", "co.jp",
    "co.nz", "co.za"
]


def parse_url(url):
    url = str(url).strip()

    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    return urlsplit(url)


def get_subdomain(hostname):

    if not hostname:
        return ""

    try:
        ipaddress.ip_address(hostname)
        return ""
    except ValueError:
        pass

    # Hosting platforms: include the tenant/account name.
    for suffix in sorted(KNOWN_HOSTING_SUFFIXES, key=len, reverse=True):
        if hostname.endswith("." + suffix):
            return hostname[:-(len(suffix) + 1)]

    parts = hostname.split(".")

    if len(parts) < 3:
        return ""

    # Handle common multi-part public suffixes.
    for suffix in MULTIPART_SUFFIXES:
        if hostname.endswith("." + suffix):
            remaining = parts[:-len(suffix.split("."))]
            return ".".join(remaining[:-1])

    # Ordinary domains.
    return ".".join(parts[:-2])


def extract_additional_features(url):

    parsed = parse_url(url)

    hostname = (parsed.hostname or "").lower()
    path = parsed.path.lower()
    query = parsed.query.lower()

    full_text = hostname + " " + path + " " + query

    has_suspicious_keyword = int(
        any(word in full_text for word in SUSPICIOUS_KEYWORDS)
    )

    has_brand_keyword = int(
        any(brand in full_text for brand in BRAND_KEYWORDS)
    )

    is_known_hosting_platform = int(
        any(
            hostname.endswith("." + suffix)
            for suffix in KNOWN_HOSTING_SUFFIXES
        )
    )

    subdomain = get_subdomain(hostname)

    subdomain_length = len(subdomain)

    domain_digit_count = sum(
        character.isdigit() for character in hostname
    )

    domain_hyphen_count = hostname.count("-")

    path_length = len(parsed.path)

    has_query_parameters = int(bool(parsed.query))

    return {
        "HasSuspiciousKeyword": has_suspicious_keyword,
        "HasBrandKeyword": has_brand_keyword,
        "IsKnownHostingPlatform": is_known_hosting_platform,
        "SubdomainLength": subdomain_length,
        "DomainDigitCount": domain_digit_count,
        "DomainHyphenCount": domain_hyphen_count,
        "PathLength": path_length,
        "HasQueryParameters": has_query_parameters
    }


if __name__ == "__main__":

    test_urls = [
        "https://member162.supportadminlive.com/",
        "https://uba-eio.pages.dev/ng/",
        "https://www.acur.me/l/fWieJ",
        "https://nhhkl.blogspot.com/",
        "https://www.ads-hfvm.vercel.app/",
        "https://www.google.com/"
    ]

    print("\n========== PHISHGUARD AI V2 FEATURE TEST ==========")

    for url in test_urls:
        print("\nURL:", url)

        for feature, value in extract_additional_features(url).items():
            print(f"{feature}: {value}")

    print("\n========== TEST COMPLETED ==========")
