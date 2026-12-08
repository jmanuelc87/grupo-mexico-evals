from io import BytesIO
from unittest.mock import patch

import pytest

from grupo_mexico_evals.download_pdfs import encode_url, fetch, filename_for


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "https://www.gmexico.com/es/información/doc.pdf",
            "https://www.gmexico.com/es/informaci%C3%B3n/doc.pdf",
        ),
        (
            "https://www.gmexico.com/es/informaci%C3%B3n/doc%20(1).pdf",
            "https://www.gmexico.com/es/informaci%C3%B3n/doc%20(1).pdf",
        ),
        (
            "https://www.gmexico.com/es/archivo con espacios.pdf?q=minería&p=100%",
            "https://www.gmexico.com/es/archivo%20con%20espacios.pdf?q=miner%C3%ADa&p=100%25",
        ),
        (
            "https://münchen.de/información.pdf",
            "https://xn--mnchen-3ya.de/informaci%C3%B3n.pdf",
        ),
    ],
)
def test_encode_url(raw, expected):
    encoded = encode_url(raw)
    assert encoded == expected
    encoded.encode("ascii")


def test_fetch_encodes_non_ascii_url_and_referer():
    class FakeResp:
        headers = {"Content-Type": "application/pdf"}

        def read(self):
            return b"%PDF-1.4"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"] = req.full_url
        seen["referer"] = req.get_header("Referer")
        return FakeResp()

    with patch("grupo_mexico_evals.download_pdfs.urlopen", side_effect=fake_urlopen):
        body, ctype = fetch(
            "https://www.gmexico.com/es/información.pdf",
            timeout=10,
            referer="https://www.gmexico.com/es/página",
        )

    assert body == b"%PDF-1.4"
    assert ctype == "application/pdf"
    assert seen["url"] == "https://www.gmexico.com/es/informaci%C3%B3n.pdf"
    assert seen["referer"] == "https://www.gmexico.com/es/p%C3%A1gina"


def test_filename_for_unquotes_percent_encoded_utf8():
    taken: set[str] = set()
    name = filename_for("https://www.gmexico.com/es/informaci%C3%B3n.pdf", taken)
    assert name == "información.pdf"
