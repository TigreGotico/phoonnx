"""``retry_download`` on the network errors that huggingface_hub raises."""
import httpx2
import pytest

from tests.conftest import retry_download


@pytest.mark.parametrize("error", [httpx2.ConnectError, httpx2.ReadTimeout, httpx2.RemoteProtocolError])
def test_a_dropped_hub_connection_is_retried(error):
    replies = [error("dropped"), error("dropped"), "file"]

    def download():
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    assert retry_download(download, base_delay=0) == "file"
    assert replies == []


def test_an_http_status_error_is_not_retried():
    calls = []

    def download():
        calls.append(1)
        raise httpx2.HTTPStatusError("404", request=None, response=None)

    with pytest.raises(httpx2.HTTPStatusError):
        retry_download(download, base_delay=0)
    assert len(calls) == 1
