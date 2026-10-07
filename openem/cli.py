# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Command line: ``openem serve`` starts the local web interface."""
from __future__ import annotations

import argparse


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="openem")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="the web interface on 127.0.0.1, running simulations on this GPU")
    s.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        from openem.ui.server import serve
        serve(port=a.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
