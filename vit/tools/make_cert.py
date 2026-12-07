"""Create a self-signed HTTPS certificate so phones can use their camera in MoveSafe.

Browsers only give web pages camera access on https:// (or localhost). This
writes certs/movesafe.crt and certs/movesafe.key, valid for localhost and every
IPv4 address of this laptop, and prints the addresses to open on the phone.

    python tools/make_cert.py           # create if missing (or if the IP changed)
    python tools/make_cert.py --force   # always recreate
    python tools/make_cert.py --print   # only print the phone addresses

The phone shows a one-time "not private" warning because the certificate is
self-signed: choose Advanced -> Proceed. Traffic stays on your Wi-Fi.
"""
from __future__ import annotations

import argparse
import datetime as dt
import ipaddress
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CERT, KEY = ROOT / "certs" / "movesafe.crt", ROOT / "certs" / "movesafe.key"


def lan_ips() -> list[str]:
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    try:   # the address used for the default route (no packet is sent)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith(("127.", "169.254.")))


def cert_ips() -> set[str]:
    from cryptography import x509

    cert = x509.load_pem_x509_certificate(CERT.read_bytes())
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    return {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}


def make(ips: list[str]) -> None:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "MoveSafe local")])
    alt = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    alt += [x509.IPAddress(ipaddress.ip_address(ip)) for ip in ips]
    now = dt.datetime.now(dt.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=825))
            .add_extension(x509.SubjectAlternativeName(alt), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .sign(key, hashes.SHA256()))
    CERT.parent.mkdir(exist_ok=True)
    KEY.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                      serialization.NoEncryption()))
    CERT.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--print", action="store_true", dest="only_print")
    ap.add_argument("--port", type=int, default=8777)
    a = ap.parse_args()
    ips = lan_ips()
    if not a.only_print:
        stale = not (CERT.exists() and KEY.exists()) or not set(ips) <= cert_ips()
        if a.force or stale:
            make(ips)
            print(f"Created HTTPS certificate in {CERT.parent}")
    print(f"  On this laptop:          https://localhost:{a.port}")
    for ip in ips:
        print(f"  On a phone (same Wi-Fi): https://{ip}:{a.port}")
    print("  The phone warns once that the connection is not private: tap Advanced -> Proceed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
