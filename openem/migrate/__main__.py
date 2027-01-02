# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""``python -m openem.migrate model.mph -o model.json``, with the files that go with the project after it"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import MOST_WORK, NotSupported, read
from .files import sort_out
from .hfss_design import given


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        "python -m openem.migrate",
        description="Turn a project of another program into an OpenEM description.",
    )
    p.add_argument("files", nargs="+", metavar="file", help="a COMSOL model (.mph, or saved as "
                   "\"Model File for Java\"), a PyAEDT script or an HFSS project (.aedt). What goes with a "
                   "COMSOL model follows it: geometry that COMSOL exported (.mphbin), its mesh as text (.mphtxt) or STEP "
                   "files. imp1.mphbin holds what the feature imp1 leaves, and a name that the project does "
                   "not have is the finished geometry")
    p.add_argument("--design", help="the design that is meant, where an HFSS project has several")
    p.add_argument("-o", "--out", help="where the description goes; without it only the report is printed")
    p.add_argument("--study", type=int, default=1, help="the solution whose model is meant, counted from 1")
    p.add_argument("--partial", action="store_true", help="leave out what is not supported")
    p.add_argument(
        "--band",
        nargs="+",
        type=float,
        metavar="GHZ",
        help="lowest and highest frequency in GHz and, "
        "if wanted, how many: for a project that does not say them, or in place of its own",
    )
    p.add_argument("--numbers", help="the list of faces and domains that comsol_numbers.java, which is in "
                   f"{os.path.dirname(os.path.abspath(__file__))}, writes in COMSOL")
    p.add_argument("--geometry", metavar="FILE", help="the finished geometry, exported from the other "
                   "program, in place of the steps in the project that draw it: a COMSOL file (.mphbin, "
                   "or .mphtxt as text), a STEP file, or a COMSOL mesh as text, best with its selections")
    p.add_argument("--shape", action="append", default=[], metavar="FEATURE=FILE", help="what one feature of the "
                   "geometry leaves, as such a file: for an imported body, a part of a library, or a feature "
                   "that is not supported; may be given more than once")
    p.add_argument("--material", action="append", default=[], metavar="NAME=PERMITTIVITY[,LOSS_TANGENT]",
                   help="a material that an HFSS design only names; may be given more than once")
    p.add_argument("--quick", action="store_true", help="for a first quick run: leave the usual cells to a small "
                   "model too, which gets finer ones otherwise")
    a = p.parse_args(argv)
    if a.band and len(a.band) not in (2, 3):
        p.error("--band takes two or three numbers")
    band = a.band and (a.band[0] * 1e9, a.band[1] * 1e9, *(int(n) for n in a.band[2:]))
    named = dict(s.partition("=")[::2] for s in a.shape)
    if not all(named.values()):
        p.error("--shape takes FEATURE=FILE, such as imp1=body.step")
    if a.geometry:
        named["geometry"] = a.geometry
    try:
        project, shapes = sort_out(a.files)
        out = read(project, a.study, a.partial, band, a.numbers, {**shapes, **named}, given(a.material),
                   a.design, 0.0 if a.quick else MOST_WORK)
    except NotSupported as e:
        print(e.report)
        print(f"error: {e}", file=sys.stderr)
        return 1
    except (ValueError, NotImplementedError, ImportError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(out.report)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(out.description, f, indent=1)
            f.write("\n")
        print(f"written: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
