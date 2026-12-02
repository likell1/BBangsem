"""Label Studio가 불러올 이미지를 로컬에서 서비스한다 (CORS 허용). data/processed/images → http://localhost:8081/"""
import functools
import http.server
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "data/processed/images"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8081


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()


http.server.ThreadingHTTPServer(("127.0.0.1", PORT), functools.partial(Handler, directory=ROOT)).serve_forever()
