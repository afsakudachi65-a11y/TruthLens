"""
url_extractor.py
================
Secure news article URL extraction and HTML parsing for TruthLens.
Implements SSRF protection, redirect verification, payload limits, and article extraction.
"""

import ipaddress
import re
import socket
import urllib.parse
from typing import Any

import requests
from bs4 import BeautifulSoup


class URLSecurityError(ValueError):
    """Raised when a URL violates security policies (e.g. SSRF, non-standard port)."""
    pass


class URLFetchError(RuntimeError):
    """Raised when an HTTP retrieval fails (e.g. timeout, paywall, 404)."""
    pass


# Default request parameters
DEFAULT_CONNECT_TIMEOUT = 4.0
DEFAULT_READ_TIMEOUT = 6.0
MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MB hard limit
MAX_REDIRECTS = 3
STANDARD_PORTS = {80, 443}

BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)


def validate_url_security(url_string: str) -> tuple[str, str, int]:
    """
    Validate that a URL uses safe HTTP/HTTPS schemes, standard ports, and does not target
    localhost, private subnets, cloud metadata, or internal services (SSRF defense).

    Args:
        url_string: The URL to inspect.

    Returns:
        Tuple of (normalized_url, hostname, port).

    Raises:
        URLSecurityError: If the URL fails any security check.
    """
    if not url_string or not isinstance(url_string, str):
        raise URLSecurityError("Please enter a valid URL.")

    url_trimmed = url_string.strip()
    try:
        parsed = urllib.parse.urlsplit(url_trimmed)
    except Exception as e:
        raise URLSecurityError(f"Malformed URL structure: {e}")

    # 1. Scheme check
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise URLSecurityError(
            f"Unsupported protocol '{scheme}://'. TruthLens only supports public http:// and https:// URLs."
        )

    # 2. Reject credentials in URL (user:pass@host)
    if parsed.username or parsed.password:
        raise URLSecurityError("URLs containing embedded username or password credentials are rejected.")

    # 3. Hostname check
    hostname = parsed.hostname
    if not hostname:
        raise URLSecurityError("URL must include a valid domain hostname.")

    hostname_clean = hostname.strip().lower()
    if len(hostname_clean) > 255:
        raise URLSecurityError("Hostname exceeds maximum allowable length.")

    # Block well-known localhost aliases
    if hostname_clean in ("localhost", "0.0.0.0", "127.0.0.1", "::1"):
        raise URLSecurityError(f"Access to local loopback address '{hostname_clean}' is prohibited.")

    if hostname_clean.endswith(".local") or hostname_clean.endswith(".internal"):
        raise URLSecurityError(f"Access to internal network domains ('{hostname_clean}') is prohibited.")

    # Check if hostname is an IP literal directly
    try:
        ip_direct = ipaddress.ip_address(hostname_clean)
        is_ip_literal = True
    except ValueError:
        is_ip_literal = False

    if is_ip_literal:
        if (
            ip_direct.is_loopback
            or ip_direct.is_private
            or ip_direct.is_link_local
            or ip_direct.is_multicast
            or ip_direct.is_reserved
            or ip_direct.is_unspecified
            or not ip_direct.is_global
        ):
            raise URLSecurityError(
                f"Access to private, local, or cloud metadata address ({hostname_clean}) is blocked for security."
            )

    # 4. Standard web ports only
    port = parsed.port
    if port is None:
        port = 443 if scheme == "https" else 80
    elif port not in STANDARD_PORTS:
        raise URLSecurityError(
            f"Non-standard web port {port} is prohibited. TruthLens only allows standard web ports (80, 443)."
        )

    # 5. DNS Resolution & IP Range Check
    try:
        addr_info = socket.getaddrinfo(
            hostname_clean,
            port,
            family=socket.AF_UNSPEC,
            proto=socket.IPPROTO_TCP,
        )
    except socket.gaierror as e:
        raise URLSecurityError(f"Unable to resolve domain '{hostname_clean}': {e}")
    except Exception as e:
        raise URLSecurityError(f"DNS lookup error for '{hostname_clean}': {e}")

    if not addr_info:
        raise URLSecurityError(f"No IP addresses resolved for domain '{hostname_clean}'.")

    # Verify every resolved candidate address
    for family, socktype, proto, canonname, sockaddr in addr_info:
        ip_str = sockaddr[0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            raise URLSecurityError(f"Invalid resolved IP address: {ip_str}")

        if (
            ip.is_loopback
            or ip.is_private
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
            or not ip.is_global
        ):
            raise URLSecurityError(
                f"Access to private, local, or cloud metadata address ({ip_str}) is blocked for security."
            )

    normalized_url = urllib.parse.urlunsplit(parsed)
    return normalized_url, hostname_clean, port


def fetch_article_html(
    url_string: str,
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    read_timeout: float = DEFAULT_READ_TIMEOUT,
    max_bytes: int = MAX_RESPONSE_BYTES,
    max_redirects: int = MAX_REDIRECTS,
) -> tuple[str, str]:
    """
    Securely retrieve HTML content with manual redirect validation, SSRF checks on every hop,
    streamed byte limits, and timeouts.

    Args:
        url_string: The initial article URL.
        connect_timeout: Maximum seconds to establish connection.
        read_timeout: Maximum seconds to read chunks.
        max_bytes: Maximum response size in bytes (2 MB default).
        max_redirects: Maximum allowed redirect hops (3 default).

    Returns:
        Tuple of (html_content, final_verified_url).
    """
    current_url = url_string
    redirect_count = 0

    session = requests.Session()
    session.headers.update({
        "User-Agent": BROWSER_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    })

    while True:
        # Validate security for current hop (DNS & IP range check)
        validated_url, _, _ = validate_url_security(current_url)

        try:
            response = session.get(
                validated_url,
                allow_redirects=False,
                stream=True,
                timeout=(connect_timeout, read_timeout),
            )
        except requests.exceptions.ConnectTimeout:
            raise URLFetchError("Connection timed out while reaching the news server.")
        except requests.exceptions.ReadTimeout:
            raise URLFetchError("Read timed out while downloading the article content.")
        except requests.exceptions.SSLError as e:
            raise URLFetchError(f"SSL/TLS certificate verification failed: {e}")
        except requests.exceptions.RequestException as e:
            raise URLFetchError(f"Network error while connecting to website: {e}")

        # Check for redirects
        if response.is_redirect or response.status_code in (301, 302, 303, 307, 308):
            redirect_count += 1
            if redirect_count > max_redirects:
                raise URLFetchError(f"Too many redirects (exceeded limit of {max_redirects}).")

            location = response.headers.get("Location")
            if not location:
                raise URLFetchError("Server returned a redirect response without a Location header.")

            # Resolve relative redirect against current URL
            current_url = urllib.parse.urljoin(current_url, location)
            response.close()
            continue

        # Handle terminal response
        if response.status_code == 200:
            content_type = response.headers.get("Content-Type", "").lower()
            if content_type and not any(t in content_type for t in ("text/html", "application/xhtml", "text/plain")):
                response.close()
                raise URLFetchError(
                    f"Unsupported content type '{content_type}'. TruthLens only supports web article pages."
                )

            # Stream content with hard byte cap
            chunks = []
            total_bytes = 0
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    chunks.append(chunk)
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        response.close()
                        raise URLFetchError(
                            f"Article response exceeds maximum allowed size ({max_bytes / (1024 * 1024):.0f} MB limit)."
                        )

            raw_bytes = b"".join(chunks)
            encoding = response.encoding or "utf-8"
            try:
                html_text = raw_bytes.decode(encoding, errors="replace")
            except Exception:
                html_text = raw_bytes.decode("utf-8", errors="replace")

            response.close()
            return html_text, validated_url

        elif response.status_code in (401, 403):
            response.close()
            raise URLFetchError(
                "Access denied (HTTP 401/403). The website may require a subscription, login, or blocked automated access."
            )
        elif response.status_code == 404:
            response.close()
            raise URLFetchError("Article not found on server (HTTP 404). Please verify the link.")
        else:
            status_code = response.status_code
            response.close()
            raise URLFetchError(f"Server responded with an unexpected status code: HTTP {status_code}.")


def extract_article_content(html_text: str) -> dict[str, str]:
    """
    Parse HTML with BeautifulSoup, strip boilerplate/ads/scripts, and extract headline and body.

    Args:
        html_text: Raw HTML string.

    Returns:
        Dict with 'title', 'body', and 'combined_text'.
    """
    soup = BeautifulSoup(html_text, "html.parser")

    # 1. Extract Title
    title = ""
    og_title = soup.find("meta", property="og:title") or soup.find("meta", attrs={"name": "og:title"})
    if og_title and getattr(og_title, "attrs", None) and og_title.attrs.get("content"):
        title = og_title.attrs["content"].strip()

    if not title:
        tw_title = soup.find("meta", property="twitter:title") or soup.find("meta", attrs={"name": "twitter:title"})
        if tw_title and getattr(tw_title, "attrs", None) and tw_title.attrs.get("content"):
            title = tw_title.attrs["content"].strip()

    if not title and soup.title and soup.title.string:
        raw_title = soup.title.string.strip()
        # Clean common title site suffixes like "Headline | Reuters" or "Headline - BBC News"
        title = re.split(r"\s+[\|\-—]\s+", raw_title)[0].strip()

    if not title:
        h1 = soup.find("h1")
        if h1:
            title = h1.get_text(" ", strip=True)

    # 2. Decompose non-content elements
    unwanted_tags = [
        "script", "style", "noscript", "nav", "header", "footer", "aside",
        "form", "button", "svg", "canvas", "video", "audio", "iframe",
    ]
    for tag in soup(unwanted_tags):
        try:
            tag.decompose()
        except Exception:
            pass

    # Decompose common ad and social widget classes (with word boundaries to avoid false matches on main wrappers)
    ad_patterns = re.compile(
        r"\b(advertisement|ad-container|social-share|cookie-banner|newsletter-signup|comments|sidebar)\b",
        flags=re.IGNORECASE,
    )
    for element in soup.find_all(attrs={"class": ad_patterns}):
        attrs = getattr(element, "attrs", None)
        if not isinstance(attrs, dict):
            continue
        raw_classes = attrs.get("class", [])
        classes = " ".join(raw_classes) if isinstance(raw_classes, list) else str(raw_classes)
        if re.search(r"\b(article|main|content|story)\b", classes, re.I):
            continue
        try:
            element.decompose()
        except Exception:
            pass

    for element in soup.find_all(attrs={"id": ad_patterns}):
        attrs = getattr(element, "attrs", None)
        if not isinstance(attrs, dict):
            continue
        elem_id = str(attrs.get("id", ""))
        if re.search(r"\b(article|main|content|story)\b", elem_id, re.I):
            continue
        try:
            element.decompose()
        except Exception:
            pass

    # 3. Locate Main Article Container
    article_container = (
        soup.find("article")
        or soup.find(attrs={"itemprop": "articleBody"})
        or soup.find(class_=re.compile(r"(article-body|story-body|entry-content|post-content)", re.I))
        or soup.find("main")
        or soup.body
    )

    paragraphs = []
    if article_container:
        for p in article_container.find_all("p"):
            text = p.get_text(" ", strip=True)
            # Retain sentences and substantive paragraphs (>35 chars)
            if len(text) > 35 and not text.lower().startswith(("cookie", "copyright", "all rights reserved")):
                paragraphs.append(text)

    # Fallback to general paragraphs if container search yielded few results
    if len(paragraphs) < 2 and soup.body:
        for p in soup.body.find_all("p"):
            text = p.get_text(" ", strip=True)
            if len(text) > 40 and text not in paragraphs:
                paragraphs.append(text)

    body = "\n\n".join(paragraphs).strip()

    if title and body:
        combined = f"{title}\n\n{body}"
    elif body:
        combined = body
    else:
        combined = title

    return {
        "title": title,
        "body": body,
        "combined_text": combined,
    }


_URL_EXTRACTION_CACHE: dict[str, dict[str, Any]] = {}
_MAX_URL_CACHE_ENTRIES = 200


def clear_url_cache() -> None:
    """Clear the URL extraction cache."""
    _URL_EXTRACTION_CACHE.clear()


def extract_news_from_url(url_string: str, use_cache: bool = True) -> dict[str, Any]:
    """
    Main entry point: validates URL, safely fetches HTML, and extracts article text.
    Caches successful extractions in memory to avoid repeated network requests.

    Args:
        url_string: User-provided URL.
        use_cache: Whether to use and populate the in-memory cache.

    Returns:
        Dict with 'success', 'title', 'body', 'combined_text', 'url', and optional 'error'.
    """
    clean_key = (url_string or "").strip().lower()
    if use_cache and clean_key in _URL_EXTRACTION_CACHE:
        return dict(_URL_EXTRACTION_CACHE[clean_key])

    try:
        html_text, final_url = fetch_article_html(url_string)
        content = extract_article_content(html_text)
    except (URLSecurityError, URLFetchError) as err:
        return {
            "success": False,
            "error": str(err),
        }
    except Exception as err:
        return {
            "success": False,
            "error": f"An unexpected error occurred while processing this URL: {err}",
        }

    combined = content["combined_text"].strip()
    words = combined.split()
    if len(words) < 5:
        return {
            "success": False,
            "error": (
                "Could not extract sufficient article text from this page (<5 readable words found). "
                "The site may use client-side rendering or restrict access. "
                "Please copy and paste the article text directly into the Text Input tab."
            ),
            "title": content.get("title", ""),
            "body": content.get("body", ""),
            "url": final_url,
        }

    res = {
        "success": True,
        "title": content["title"],
        "body": content["body"],
        "combined_text": combined,
        "word_count": len(words),
        "url": final_url,
    }
    if use_cache and clean_key:
        if len(_URL_EXTRACTION_CACHE) >= _MAX_URL_CACHE_ENTRIES:
            oldest_key = next(iter(_URL_EXTRACTION_CACHE))
            _URL_EXTRACTION_CACHE.pop(oldest_key, None)
        _URL_EXTRACTION_CACHE[clean_key] = res

    return res
