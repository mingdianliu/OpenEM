# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Command line: ``openem serve`` starts the local web interface."""
from __future__ import annotations

import argparse

SERVE = """The pages of the site and the API behind them, on 127.0.0.1 only. OPENEM_ENGINE=cpu
runs simulations on the numpy solver, for a machine without a GPU. With --public-origin and
--auth-url the server can sit behind a reverse proxy of a site that has its own sign-in; see
docs/chat.md."""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="openem")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="the web interface on 127.0.0.1, running simulations on this "
                                     "machine", description=SERVE)
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--data", default="openem_projects",
                   help="folder that keeps the projects of the chat page (default: ./openem_projects)")
    s.add_argument("--max-cells", type=int, default=None,
                   help="largest grid a run may have, absorber included (default: 50 million)")
    s.add_argument("--max-minutes", type=float, default=None,
                   help="stop a run that takes longer (needs OPENEM_ENGINE=cpu)")
    s.add_argument("--public-origin", action="append", default=[], metavar="ORIGIN",
                   help="origin of a reverse proxy that forwards to this server, for example "
                        "https://example.org; may be given more than once")
    s.add_argument("--auth-url", default=None, metavar="URL",
                   help="address on this machine that tells whether a visitor who came through the "
                        "proxy is signed in (required with --public-origin)")
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        from openem.ui.server import serve
        serve(port=a.port, data=a.data, max_cells=a.max_cells, max_minutes=a.max_minutes,
              public_origins=a.public_origin, auth_url=a.auth_url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
