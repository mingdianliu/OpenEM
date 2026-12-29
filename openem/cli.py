# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Command line: ``openem serve`` starts the local web interface, ``openem node`` makes this
machine solve runs for a server."""
from __future__ import annotations

import argparse

SERVE = """The pages of the site and the API behind them, on 127.0.0.1 only. OPENEM_ENGINE=cpu
runs simulations on the numpy solver, for a machine without a GPU. With --public-origin and
--auth-url the server can sit behind a reverse proxy of a site that has its own sign-in; see
docs/chat.md. With --node-token-file other machines can solve the larger runs for it."""

NODE = """A compute node: asks a server started with --node-token-file for runs, solves them on
this machine (its GPU, or the numpy solver with OPENEM_ENGINE=cpu) and sends the results back.
The node calls the server, so it needs no open port. See docs/chat.md."""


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
    s.add_argument("--invite-path", default=None, metavar="PATH",
                   help="path of the site that signs a visitor in when it is sent the token of "
                        "an invitation, for example /api/join; with it a link to a page that "
                        "ends in #token=... signs the visitor in first")
    s.add_argument("--node-token-file", default=None, metavar="FILE",
                   help="let compute nodes (openem node) solve runs for this server; the file "
                        "holds the secret they have to send, at least 20 characters")
    s.add_argument("--node-max-cells", type=int, default=None,
                   help="largest grid a compute node is given (default: 200 million)")
    s.add_argument("--node-max-minutes", type=float, default=None,
                   help="longest the solving may take on a compute node (default: 30)")
    n = sub.add_parser("node", help="solve runs for a server on this machine", description=NODE)
    n.add_argument("--server", required=True, metavar="URL",
                   help="address of the server, with its path behind a reverse proxy, for "
                        "example https://example.org/openem")
    n.add_argument("--token-file", required=True, metavar="FILE",
                   help="file with the secret of the server's --node-token-file")
    n.add_argument("--name", default="node", help="what the server calls this machine")
    n.add_argument("--work", default=None, help="folder for the files of the run in hand")
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        from openem.ui.server import serve
        serve(port=a.port, data=a.data, max_cells=a.max_cells, max_minutes=a.max_minutes,
              public_origins=a.public_origin, auth_url=a.auth_url, invite_path=a.invite_path,
              node_token_file=a.node_token_file, node_max_cells=a.node_max_cells,
              node_max_minutes=a.node_max_minutes)
    elif a.cmd == "node":
        import pathlib

        from openem.ui import nodes
        try:
            nodes.serve(a.server, pathlib.Path(a.token_file).read_text(), a.name, a.work)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
