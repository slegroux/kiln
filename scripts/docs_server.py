"""Serves a folder on localhost, with the byte ranges browsers need for video.

``python -m http.server`` answers every request with the whole file, and
Safari won't play an MP4 from a server that ignores ``Range``. This adds
single-range support (206 Partial Content) and nothing else.

Usage: ``python3 scripts/docs_server.py DIRECTORY PORT``. Started by
``scripts/docs_publish.sh``; it only listens on 127.0.0.1.
"""

import os
import re
import sys
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

_RANGE = re.compile(r"bytes=(\d*)-(\d*)$")


class RangeHandler(SimpleHTTPRequestHandler):
    """A static-file handler that honours one ``Range: bytes=a-b`` per request."""

    def send_head(self):
        match = _RANGE.match(self.headers.get("Range", "").strip())
        path = self.translate_path(self.path)
        if not match or os.path.isdir(path) or not os.path.isfile(path):
            return super().send_head()
        size = os.path.getsize(path)
        first, last = match.groups()
        if first:
            start, end = int(first), int(last) if last else size - 1
        elif last:  # "bytes=-n": the last n bytes
            start, end = max(size - int(last), 0), size - 1
        else:
            return super().send_head()
        end = min(end, size - 1)
        if start > end or start >= size:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return None
        file = open(path, "rb")  # noqa: SIM115 - closed by copyfile's caller
        file.seek(start)
        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self._remaining = end - start + 1
        return file

    def copyfile(self, source, outputfile):
        remaining = getattr(self, "_remaining", None)
        if remaining is None:
            return super().copyfile(source, outputfile)
        self._remaining = None
        while remaining > 0:
            chunk = source.read(min(remaining, 1 << 16))
            if not chunk:
                break
            outputfile.write(chunk)
            remaining -= len(chunk)
        return None

    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")  # a refresh shows the latest publish
        super().end_headers()

    def log_message(self, format, *args):  # quiet: it runs in the background
        pass


def main() -> None:
    directory, port = sys.argv[1], int(sys.argv[2])
    handler = partial(RangeHandler, directory=directory)
    ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()


if __name__ == "__main__":
    main()
