import socket

import pytest

from phoonnx.reference_audio import check_reference_url, is_public_address

REFUSED = [
    "127.0.0.1", "10.0.0.1", "172.16.0.1", "192.168.1.1", "169.254.169.254",
    "100.64.0.1", "100.77.120.109", "100.127.255.254", "0.0.0.0", "224.0.0.1",
    "192.0.2.1", "198.18.0.1", "240.0.0.1", "::1", "fe80::1", "fc00::1",
    "fd7a:115c:a1e0::1", "::ffff:127.0.0.1", "::ffff:100.64.0.1",
    "64:ff9b::7f00:1",
]
ACCEPTED = ["1.1.1.1", "8.8.8.8", "93.184.216.34", "2606:4700:4700::1111"]


def resolve_to(monkeypatch, *addresses):
    monkeypatch.setattr(
        socket, "getaddrinfo",
        lambda host, port: [(0, 0, 0, "", (a, 0)) for a in addresses])


@pytest.mark.parametrize("address", REFUSED)
def test_non_global_address_is_refused(monkeypatch, address):
    resolve_to(monkeypatch, address)
    assert is_public_address("example.test") is False
    with pytest.raises(ValueError, match="resolves inside this network"):
        check_reference_url("http://example.test/ref.wav")


@pytest.mark.parametrize("address", ACCEPTED)
def test_global_address_is_accepted(monkeypatch, address):
    resolve_to(monkeypatch, address)
    assert is_public_address("example.test") is True
    check_reference_url("http://example.test/ref.wav")


@pytest.mark.parametrize("private", ["100.77.120.109", "10.0.0.1"])
def test_one_non_global_address_refuses_the_host(monkeypatch, private):
    resolve_to(monkeypatch, "93.184.216.34", private)
    assert is_public_address("example.test") is False
