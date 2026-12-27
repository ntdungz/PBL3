"""Phục vụ results/viz/ qua HTTP cục bộ và mở trình xem 3D.

    .venv/bin/python -m viz.serve                       # liệt kê các bản đã xuất
    .venv/bin/python -m viz.serve core_leo_telesat_load3_seed1 [--port 8765] [--no-browser]
"""
from __future__ import annotations

import argparse
import functools
import http.server
import webbrowser

from viz.export import VIZ_DIR


def serve(name: str, port: int = 8765, open_browser: bool = True) -> None:
    if not (VIZ_DIR / name / "manifest.json").exists():
        raise SystemExit(f"chưa có {VIZ_DIR / name}/manifest.json — chạy viz.export trước")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(VIZ_DIR))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{port}/{name}/index.html"
    print(f"trình xem: {url}  (Ctrl+C để dừng)")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if not a.name:
        found = sorted(p.parent.name for p in VIZ_DIR.glob("*/manifest.json"))
        print("các bản đã xuất:" if found else "chưa có bản nào — chạy viz.export trước")
        for n in found:
            print("  ", n)
        return
    serve(a.name, a.port, not a.no_browser)


if __name__ == "__main__":
    main()
