#!/usr/bin/env python3
"""Dual HTTP / HTTPS development server for Kinetic Lyric Visualizer.

Provides HTTPS to unlock navigator.mediaDevices.getUserMedia (microphone access)
across remote mobile browsers on the local network (iOS Safari, Android Chrome).
"""

import argparse
import http.server
import os
import ssl
import sys
import threading


def run_http(port=8090, directory="."):
    handler = http.server.SimpleHTTPRequestHandler
    server = http.server.ThreadingHTTPServer(("0.0.0.0", port), lambda *args, **kwargs: handler(*args, directory=directory, **kwargs))
    print(f"[HTTP]  Serving at http://0.0.0.0:{port}")
    server.serve_forever()


def run_https(port=8443, certfile="ssl/cert.pem", keyfile="ssl/key.pem", directory="."):
    if not (os.path.exists(certfile) and os.path.exists(keyfile)):
        print(f"[HTTPS] SSL certs not found at {certfile} / {keyfile}. HTTPS server skipped.")
        return

    handler = http.server.SimpleHTTPRequestHandler
    server = http.server.ThreadingHTTPServer(("0.0.0.0", port), lambda *args, **kwargs: handler(*args, directory=directory, **kwargs))
    
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=certfile, keyfile=keyfile)
    server.socket = ctx.wrap_socket(server.socket, server_side=True)

    print(f"[HTTPS] Serving at https://0.0.0.0:{port} (Unlocks Web Microphone across LAN)")
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve visualizer over HTTP and HTTPS.")
    parser.add_argument("--http-port", type=int, default=8090, help="HTTP port")
    parser.add_argument("--https-port", type=int, default=8443, help="HTTPS port")
    parser.add_argument("--dir", default=".", help="Directory to serve")
    args = parser.parse_args()

    t_http = threading.Thread(target=run_http, args=(args.http_port, args.dir), daemon=True)
    t_http.start()

    # Run HTTPS on main thread
    run_https(args.https_port, directory=args.dir)
