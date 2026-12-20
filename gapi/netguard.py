"""H10: webhook URL safety check (SSRF guard).

https only, no userinfo, the hostname must resolve, and every resolved address
must be globally routable. Rejects loopback, private, link-local (including
169.254.169.254), multicast, reserved, unspecified, and the IPv6 equivalents
(::1, fc00::/7, fe80::/10). There is a small DNS-rebinding window between this
check and the connection; delivery re-validates right before connecting.
"""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse


class WebhookURLError(ValueError):
    """The webhook URL is not allowed."""


def check_webhook_url(url, resolver=socket.getaddrinfo):
    p = urlparse(url)
    if p.scheme != "https":
        raise WebhookURLError("webhook URL must use https")
    if p.username is not None or p.password is not None:
        raise WebhookURLError("webhook URL must not contain userinfo")
    host = p.hostname
    if not host:
        raise WebhookURLError("webhook URL must have a hostname")
    try:
        infos = resolver(host, p.port or 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise WebhookURLError(f"webhook hostname does not resolve: {host}") from exc
    addrs = {info[4][0] for info in infos}
    if not addrs:
        raise WebhookURLError("webhook hostname resolved to no addresses")
    for a in sorted(addrs):
        ip = ipaddress.ip_address(a)
        if (not ip.is_global) or ip.is_multicast or ip.is_reserved or ip.is_loopback \
                or ip.is_link_local or ip.is_unspecified:
            raise WebhookURLError(f"webhook address is not globally routable: {a}")
    return True