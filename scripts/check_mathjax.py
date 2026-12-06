"""Render the built docs locally and report MathJax errors.

This is a local check: ``mkdocs build --strict`` validates Markdown, links and
navigation, but MathJax parses formulas in the browser.  The script builds the
site, serves it on an ephemeral local port and asks agent-browser to inspect
each rendered page for ``mjx-merror`` elements.

Usage:
    uv run python scripts/check_mathjax.py
    uv run python scripts/check_mathjax.py course/ch03/3.5
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
SESSION = "mathjax-check"
ERROR_QUERY = """JSON.stringify({
  errors: [...new Set([
    ...document.querySelectorAll("mjx-merror"),
    ...document.querySelectorAll("[data-mjx-error]")
  ].map((node) => node.textContent.trim()))],
  math: document.querySelectorAll("mjx-container").length
})"""


class _QuietHandler(SimpleHTTPRequestHandler):
    """Serve files without printing one log line per asset request."""

    def log_message(self, format: str, *args: object) -> None:
        return


def _browser(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["agent-browser", "--session", SESSION, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _page_urls(targets: list[str]) -> list[tuple[str, str]]:
    if targets:
        paths = []
        for target in targets:
            path = SITE / target.strip("/")
            paths.append(path / "index.html" if path.is_dir() else path)
    else:
        paths = sorted(SITE.rglob("index.html"))

    pages: list[tuple[str, str]] = []
    for path in paths:
        if not path.is_file():
            continue
        relative = path.parent.relative_to(SITE)
        url_path = "" if relative == Path(".") else f"{relative.as_posix()}/"
        pages.append(
            (
                str(relative / "index.html" if relative != Path(".") else "index.html"),
                url_path,
            )
        )
    return pages


def main() -> int:
    if shutil.which("agent-browser") is None:
        print(
            "agent-browser is required for the browser-side MathJax check",
            file=sys.stderr,
        )
        return 2

    subprocess.run(
        ["uv", "run", "mkdocs", "build", "--strict"],
        cwd=ROOT,
        check=True,
    )

    handler = partial(_QuietHandler, directory=str(SITE))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]

    pages = _page_urls(sys.argv[1:])
    failures = 0
    try:
        for label, url_path in pages:
            url = f"http://127.0.0.1:{port}/{url_path}"
            opened = _browser("open", url)
            if opened.returncode != 0:
                print(f"FAIL open {label}: {opened.stderr.strip()}")
                failures += 1
                continue
            _browser("wait", "1200")
            result = _browser("eval", ERROR_QUERY)
            try:
                payload = json.loads(result.stdout.strip())
                if isinstance(payload, str):
                    payload = json.loads(payload)
            except json.JSONDecodeError:
                print(
                    f"FAIL eval {label}: {result.stdout.strip() or result.stderr.strip()}"
                )
                failures += 1
                continue
            errors = payload.get("errors", [])
            if errors:
                failures += 1
                print(f"FAIL {label}: {errors}")
            elif payload.get("math", 0) == 0:
                print(f"WARN {label}: no MathJax container rendered")
            else:
                print(f"ok   {label}: {payload['math']} formulas")
    finally:
        _browser("close")
        server.shutdown()
        server.server_close()

    if failures:
        print(f"{failures} page(s) failed", file=sys.stderr)
        return 1
    print("MathJax check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
