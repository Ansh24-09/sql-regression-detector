import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from sqlregress import comment


@pytest.fixture
def github():
    """A fake of the three GitHub endpoints the commenter uses."""
    comments = [{"id": i, "body": "hi"} for i in range(100)]  # a full first page

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, obj):
            data = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self):
            return json.loads(self.rfile.read(int(self.headers["Content-Length"])))["body"]

        def do_GET(self):
            page = int(self.path.rsplit("page=", 1)[1])
            self._reply(comments[(page - 1) * 100:page * 100])

        def do_POST(self):
            comments.append({"id": len(comments), "body": self._body(), "html_url": "new"})
            self._reply(comments[-1])

        def do_PATCH(self):
            c = comments[int(self.path.rsplit("/", 1)[1])]
            c.update(body=self._body(), html_url="updated")
            self._reply(c)

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", comments
    srv.shutdown()


def test_one_comment_is_created_then_updated(github):
    api, comments = github
    assert comment.upsert(api, "o/r", 1, "t", "first") == "new"
    assert comment.upsert(api, "o/r", 1, "t", "second") == "updated"
    assert len(comments) == 101
    assert comments[-1]["body"].endswith("second")


def test_long_reports_are_truncated(github):
    api, comments = github
    comment.upsert(api, "o/r", 1, "t", "row\n" * 50_000)
    assert len(comments[-1]["body"]) < 65_536 and "truncated" in comments[-1]["body"]
