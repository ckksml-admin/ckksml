"""A web page that sends encrypted samples to a model: the page encrypts and decrypts, and this server only computes.

    python serve.py                      # then open http://localhost:8000

It needs ckksml and ckksml-engine. The engine has no published package yet: build it from its repository, after
`ci/build_web.sh`, which compiles the part for the browser.

The server is Python's own http.server, which is enough for an example and not for production.
"""

import tempfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from sklearn.datasets import load_iris

from ckksml.deployment import FHEModelDev, FHEModelServer
from ckksml.sklearn import LogisticRegression
from ckksml.web import save_web_client

LARGEST = 64 << 20      # bytes of a request

iris = load_iris(as_frame=True)
X, y = iris.data.to_numpy(), iris.target_names[iris.target]
model = LogisticRegression(ckks_params={"backend": "ckksml-engine"}, max_iter=1000).fit(X, y).compile(X)

folder = Path(tempfile.mkdtemp())
FHEModelDev(folder / "server", model).save()
save_web_client(model, folder / "page" / "client")
page = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
(folder / "page" / "index.html").write_text(page, encoding="utf-8")
server = FHEModelServer(folder / "server")
keys = {}               # the evaluation keys of each visitor


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".wasm": "application/wasm"}

    def do_POST(self):
        visitor, size = self.headers.get("X-Visitor", ""), int(self.headers.get("Content-Length", 0))
        if not 0 < size <= LARGEST:
            return self.send_error(413)
        body = self.rfile.read(size)
        if self.path == "/keys":
            keys[visitor] = body
            return self.answer(b"")
        if self.path != "/predict" or visitor not in keys:
            return self.send_error(404)
        try:
            self.answer(server.run(body, keys[visitor]))
        except ValueError as problem:
            self.send_error(400, str(problem))

    def answer(self, body: bytes):
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    print("http://localhost:8000")
    ThreadingHTTPServer(("127.0.0.1", 8000), partial(Handler, directory=folder / "page")).serve_forever()
