"""Crawl a website and download every PDF it links to.

Standard library only. Example:

    uv run python -m grupo_mexico_evals.download_pdfs <start-url> \
        --output <output-dir> --depth 3
"""

import argparse
import hashlib
import re
import sys
import time
from collections import deque
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urldefrag, urljoin, urlparse
from urllib.request import Request, urlopen

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,es;q=0.8",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
}
SKIP_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico", ".css", ".js",
    ".zip", ".rar", ".mp4", ".mp3", ".avi", ".mov", ".doc", ".docx", ".xls",
    ".xlsx", ".ppt", ".pptx", ".woff", ".woff2", ".ttf",
)


class LinkParser(HTMLParser):
    """Collects href/src/data-* style URLs from an HTML document."""

    def __init__(self) -> None:
        super().__init__()
        self.links: set[str] = set()

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if value and name in ("href", "src", "data", "data-href", "data-url"):
                self.links.add(value.strip())


def fetch(url: str, timeout: int, referer: str | None = None) -> tuple[bytes, str]:
    headers = dict(BROWSER_HEADERS)
    if referer:
        headers["Referer"] = referer
        headers["Sec-Fetch-Site"] = "same-origin"
    req = Request(url, headers=headers)
    with urlopen(req, timeout=timeout) as resp:
        return resp.read(), resp.headers.get("Content-Type", "").lower()


def is_pdf_url(url: str) -> bool:
    return urlparse(url).path.lower().endswith(".pdf")


def same_site(url: str, root_host: str) -> bool:
    host = urlparse(url).netloc.lower().removeprefix("www.")
    return host == root_host or host.endswith("." + root_host)


def filename_for(url: str, taken: set[str]) -> str:
    name = unquote(Path(urlparse(url).path).name) or "document.pdf"
    name = re.sub(r"[^\w.\- ()]", "_", name)
    if name in taken:
        stem, suffix = Path(name).stem, Path(name).suffix or ".pdf"
        name = f"{stem}_{hashlib.sha1(url.encode()).hexdigest()[:8]}{suffix}"
    taken.add(name)
    return name


def crawl(start: str, depth: int, max_pages: int, delay: float, timeout: int,
          same_domain_pdfs: bool) -> set[str]:
    """Breadth-first crawl of same-site HTML pages; returns discovered PDF URLs."""
    root_host = urlparse(start).netloc.lower().removeprefix("www.")
    queue = deque([(start, 0)])
    seen = {start}
    pdfs: set[str] = set()
    pages = 0

    while queue and pages < max_pages:
        url, level = queue.popleft()
        try:
            body, ctype = fetch(url, timeout)
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            print(f"  ! skip {url}: {exc}", file=sys.stderr)
            continue
        pages += 1

        if "pdf" in ctype:  # a page URL that is really a PDF
            pdfs.add(url)
            continue
        if "html" not in ctype:
            continue

        print(f"[{pages}] depth={level} {url}  (pdfs so far: {len(pdfs)})")
        parser = LinkParser()
        parser.feed(body.decode("utf-8", errors="replace"))

        for raw in parser.links:
            if raw.startswith(("mailto:", "tel:", "javascript:", "#")):
                continue
            link, _ = urldefrag(urljoin(url, raw))
            if urlparse(link).scheme not in ("http", "https"):
                continue
            if is_pdf_url(link):
                if not same_domain_pdfs or same_site(link, root_host):
                    pdfs.add(link)
                continue
            if (link in seen or level >= depth or not same_site(link, root_host)
                    or link.lower().endswith(SKIP_EXTENSIONS)):
                continue
            seen.add(link)
            queue.append((link, level + 1))
        time.sleep(delay)

    return pdfs


def download(urls: set[str], out_dir: Path, delay: float, timeout: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    taken = {p.name for p in out_dir.glob("*.pdf")}
    ok = skipped = failed = 0

    for i, url in enumerate(sorted(urls), 1):
        base = unquote(Path(urlparse(url).path).name) or "document.pdf"
        base = re.sub(r"[^\w.\- ()]", "_", base)
        target = out_dir / base
        if target.exists():
            # Same name may be a different file from another folder; disambiguate.
            if (out_dir / ".sources" / (base + ".url")).exists() and \
                    (out_dir / ".sources" / (base + ".url")).read_text() == url:
                skipped += 1
                print(f"({i}/{len(urls)}) exists  {base}")
                continue
            base = filename_for(url, taken)
            target = out_dir / base
        taken.add(base)

        try:
            body, _ = fetch(url, timeout)
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            failed += 1
            print(f"({i}/{len(urls)}) FAILED  {url}: {exc}", file=sys.stderr)
            continue
        if not body.startswith(b"%PDF"):
            failed += 1
            print(f"({i}/{len(urls)}) not a PDF {url}", file=sys.stderr)
            continue

        target.write_bytes(body)
        src = out_dir / ".sources"
        src.mkdir(exist_ok=True)
        (src / (base + ".url")).write_text(url)
        ok += 1
        print(f"({i}/{len(urls)}) saved   {base} ({len(body) / 1024:.0f} KB)")
        time.sleep(delay)

    print(f"\nDone: {ok} downloaded, {skipped} already present, {failed} failed -> {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description="Download all PDFs linked from a website.")
    p.add_argument("url", help="Start URL of the site to crawl")
    p.add_argument("-o", "--output", type=Path, required=True,
                   help="Directory to save the PDFs in")
    p.add_argument("-d", "--depth", type=int, default=2, help="Link depth to crawl (default 2)")
    p.add_argument("--max-pages", type=int, default=300, help="Max HTML pages to visit")
    p.add_argument("--delay", type=float, default=0.5, help="Seconds between requests")
    p.add_argument("--timeout", type=int, default=30)
    p.add_argument("--include-external", action="store_true",
                   help="Also download PDFs hosted on other domains")
    args = p.parse_args()

    pdfs = crawl(args.url, args.depth, args.max_pages, args.delay, args.timeout,
                 same_domain_pdfs=not args.include_external)
    print(f"\nFound {len(pdfs)} PDF links")
    download(pdfs, args.output, args.delay, args.timeout)


if __name__ == "__main__":
    main()
