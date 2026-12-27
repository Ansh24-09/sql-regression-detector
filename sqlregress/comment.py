"""Create or update the gate's single comment on a pull request."""
from __future__ import annotations

import json
import urllib.request

MAX_BODY = 65_000  # GitHub rejects comments over 65,536 characters


def _call(method: str, url: str, token: str, payload: dict | None = None):
    req = urllib.request.Request(
        url, method=method, data=None if payload is None else json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                 "Content-Type": "application/json", "User-Agent": "sqlregress"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def upsert(api: str, repo: str, pr: int, token: str, markdown: str, key: str = "") -> str:
    """key separates several checks on one pull request. Returns the comment's URL. Raises urllib.error.URLError when GitHub refuses."""
    if len(markdown) > MAX_BODY:
        markdown = markdown[:MAX_BODY].rsplit("\n", 1)[0] + "\n\n_Report truncated; see the job summary._"
    marker = f"<!-- sql-plan-check {key} -->"
    body = f"{marker}\n{markdown}"
    base = f"{api}/repos/{repo}/issues"
    page = 1
    while True:
        batch = _call("GET", f"{base}/{pr}/comments?per_page=100&page={page}", token)
        for c in batch:
            if (c.get("body") or "").startswith(marker):
                return _call("PATCH", f"{base}/comments/{c['id']}", token, {"body": body})["html_url"]
        if len(batch) < 100:
            return _call("POST", f"{base}/{pr}/comments", token, {"body": body})["html_url"]
        page += 1
