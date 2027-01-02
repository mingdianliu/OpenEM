#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Check every array access of every kernel against the size of the array.

Usage, from the repository root, on a machine with a GPU::

    python3 tools/check_bounds.py golden                     # every case of tools/golden.py
    python3 tools/check_bounds.py golden iso_pml,tfsf_box    # some of them
    python3 tools/check_bounds.py description a.json 2000    # a description, at most 2000 steps

or in a program::

    with check_bounds.checking() as found:
        openem.run(sim)
    print(found.report())

A read outside an array raises nothing on a GPU as long as the address belongs to some other array:
it returns a foreign number, and only where no memory is mapped does the run end, with
CUDA_ERROR_ILLEGAL_ADDRESS. So the same fault can pass a thousand times.

How it works: the solver runs as always, CUDA graph included, with kernels compiled from the same
sources after one change of the text. Every pointer becomes a :code:`Ptr`, which knows the length of
its array and keeps that knowledge through offsets and helper functions. An index outside is counted
with the lowest and the highest value seen and goes to a dummy instead of the memory. The launcher
hands over the lengths, and checks on the way that the number of arguments, their types and their
layout are those of the kernel, and that no array of a captured graph is released while the graph is
in use. The numbers of a run without a finding are those of the ordinary kernels up to rounding: the
compiler may group the operations of the changed text differently.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

TYPES = {"float": "f4", "double": "f8", "int": "i4", "unsigned int": "u4", "unsigned short": "u2",
         "unsigned char": "u1", "long long": "i8", "float2": "c8", "double2": "c16"}
_TYPE = "|".join(sorted(TYPES, key=len, reverse=True))
_POINTER = re.compile(rf"\b((?:const\s+)?(?:{_TYPE}))\s*\*\s*(?:const\s+)?(?:__restrict__\s*)?(?=[A-Za-z_])")
_PARAMETER = re.compile(rf"^(const\s+)?({_TYPE})\s*\*\s*(const\s*\*\s*)?(?:__restrict__\s*)?(\w+)$")
_FUNCTION = re.compile(r"(extern\s+\"C\"\s+__global__[^;{}()]*?(?:__launch_bounds__\([^)]*\)[^;{}()]*?)?"
                       r"|__device__[^;{}()]*?)\b(\w+)\s*\(")

#: The lengths of an array are in elements. ``OUTSIDE`` holds, for each parameter of each kernel of a
#: file, how many accesses missed the array and the lowest and the highest index among them.
PRELUDE = """
extern "C" __device__ long long openem_outside[%d];
extern "C" __device__ double openem_dummy[4];
template <class T> struct Ptr {
    T* p; long long n; long long at; int slot;
    __device__ Ptr() {}
    __device__ Ptr(T* q) : p(q), n(1LL << 62), at(0), slot(0) {}
    __device__ Ptr(T* q, long long m, long long a, int s) : p(q), n(m), at(a), slot(s) {}
    template <class U> __device__ Ptr(const Ptr<U>& o) : p(o.p), n(o.n), at(o.at), slot(o.slot) {}
    __device__ T& operator[](long long i) const {
        i += at;
        if (i >= 0 && i < n) return p[i];
        atomicAdd((unsigned long long*)&openem_outside[3 * slot], 1ULL);
        atomicMin(&openem_outside[3 * slot + 1], i);
        atomicMax(&openem_outside[3 * slot + 2], i);
        return *(T*)(void*)openem_dummy;
    }
    __device__ T& operator*() const { return (*this)[0]; }
    __device__ Ptr operator+(long long i) const { return Ptr(p, n, at + i, slot); }
    __device__ Ptr& operator+=(long long i) { at += i; return *this; }
};
template <class T> struct PtrTable {
    T* const* p; const long long* sizes; long long n; int slot;
    __device__ PtrTable(T* const* q, const long long* s, long long m, int k)
        : p(q), sizes(s), n(m), slot(k) {}
    __device__ Ptr<T> operator[](long long i) const {
        const bool there = i >= 0 && i < n;
        return Ptr<T>(there ? p[i] : (T*)0, there ? sizes[i] : 0, 0, slot);
    }
};
template <class U, class T> __device__ Ptr<U> recast(const Ptr<T>& o) {
    return Ptr<U>((U*)(o.p + o.at), (o.n - o.at) * (long long)sizeof(T) / (long long)sizeof(U), 0, o.slot);
}
"""


def _closing(text: str, at: int) -> int:
    """Where the bracket that opens at ``at`` closes."""
    depth = 0
    for i in range(at, len(text)):
        depth += text[i] in "([{"
        depth -= text[i] in ")]}"
        if depth == 0:
            return i
    raise ValueError("a bracket is not closed")


def checked(code: str) -> tuple[str, dict[str, list[dict]]]:
    """The source with checked pointers, and the parameters of its kernels: ``{"name", "type",
    "slot"}``, with ``type`` None for a number, and ``table`` set for an array of pointers."""
    code = re.sub(r"/\*.*?\*/", " ", re.sub(r"//[^\n]*", "", code), flags=re.S)
    out, kernels, at, slots = [], {}, 0, 1
    for m in _FUNCTION.finditer(code):
        if m.start() < at:
            continue
        opening, is_kernel = m.end() - 1, "__global__" in m.group(1)
        closing = _closing(code, opening)
        body = code.index("{", closing)
        out.append(code[at:m.start()])
        declared, made, known = [], [], []
        for word in code[opening + 1:closing].split(","):
            word = " ".join(word.split())
            p = _PARAMETER.match(word)
            if p is None:
                if "*" in word:
                    raise ValueError(f"{m.group(2)}: a pointer of an unknown form, {word!r}")
                declared.append(word)
                known.append({"name": word.split()[-1], "type": None})
                continue
            kind, table, name = (p.group(1) or "") + p.group(2), bool(p.group(3)), p.group(4)
            known.append({"name": name, "type": p.group(2), "table": table, "slot": slots})
            if not is_kernel:
                declared.append(f"const Ptr<{kind}> {name}")
                continue
            if table:
                declared += [f"{kind}* const* {name}__p", f"const long long {name}__n",
                             f"const long long* {name}__s"]
                made.append(f"const PtrTable<{kind}> {name}({name}__p, {name}__s, {name}__n, {slots});")
            else:
                declared += [f"{kind}* {name}__p", f"const long long {name}__n"]
                made.append(f"const Ptr<{kind}> {name}({name}__p, {name}__n, 0, {slots});")
            slots += 1
        head = m.group(1)
        if not is_kernel:                                   # a helper may return a pointer
            head = _POINTER.sub(lambda q: f"Ptr<{q.group(1)}> ", head + "x")[:-1]
        end = _closing(code, body)
        inside = _POINTER.sub(lambda q: f"Ptr<{q.group(1)}> ", code[body + 1:end])
        inside = re.sub(r"reinterpret_cast<\s*((?:const\s+)?\w+)\s*\*\s*>", r"recast<\1>", inside)
        out.append(f"{head}{m.group(2)}({', '.join(declared)})\n{{\n{' '.join(made)}\n{inside}}}")
        at = end + 1
        if is_kernel:
            kernels[m.group(2)] = known
    out.append(code[at:])
    return PRELUDE % (3 * slots) + "".join(out), kernels


class Findings:
    """What the checked launches came across. ``problems`` holds sentences; ``launched`` counts."""

    def __init__(self) -> None:
        self.problems: list[str] = []
        self.launched: dict[str, int] = {}
        self.names: set[str] = set()
        self._modules: list = []
        self._sizes: dict[int, int] = {}          # address of every array that is alive -> its bytes
        self._captured: dict[int, str] = {}       # address -> kernel of the graph in use
        self._tables: dict[int, object] = {}      # address of an array of pointers -> their lengths

    def _say(self, sentence: str) -> None:
        if sentence not in self.problems:
            self.problems.append(sentence)

    def collect(self) -> None:
        """Read the counters of the kernels."""
        import cupy as cp
        cp.cuda.runtime.deviceSynchronize()
        for name, outside, kernels in self._modules:
            seen = cp.asnumpy(outside).reshape(-1, 3)
            for kernel, known in kernels.items():
                for p in known:
                    if p["type"] and seen[p["slot"], 0]:
                        count, low, high = (int(v) for v in seen[p["slot"]])
                        self._say(f"{kernel} ({name}): {count:,} accesses outside {p['name']}, "
                                  f"indices {low:,} to {high:,}")

    def report(self) -> str:
        never = sorted(self.names - set(self.launched))
        return "\n".join([*self.problems, f"{len(self.problems)} problems; {len(self.launched)} of "
                          f"{len(self.names)} kernels launched, {sum(self.launched.values()):,} times",
                          "not launched: " + (", ".join(never) or "none")])


@contextlib.contextmanager
def checking():
    """Within this context, every solver that loads its own kernels gets checked ones."""
    import cupy as cp
    from openem import device, solver, tilted_gpu  # noqa: F401 (loaded before it is looked through)

    found, made, aside = Findings(), {}, cp.cuda.Stream()

    class Memory(cp.cuda.MemoryHook):
        name = "check_bounds"

        def malloc_postprocess(self, **kw):
            if kw["mem_ptr"]:
                found._sizes[kw["mem_ptr"]] = kw["size"]

        def free_postprocess(self, **kw):
            found._sizes.pop(kw["mem_ptr"], None)
            if kw["mem_ptr"] in found._captured:
                found._say(f"an array of {found._captured[kw['mem_ptr']]} was released while the graph "
                           "that uses it was still in use")

    class Kernels(device.Kernels):
        def __init__(self, options=device.NVRTC_OPTIONS):
            if options not in made:
                made[options] = load(options)
            self._fn = dict(made[options])           # a caller may put something in the place of a kernel

    def load(options):
        functions = {}
        for path in sorted(device.KERNEL_DIR.glob("*.cu")):
            code, kernels = checked(path.read_text(encoding="utf-8"))
            module = cp.RawModule(code=code, options=options, backend="nvrtc")
            slots = 1 + max(p["slot"] for known in kernels.values() for p in known if p["type"])
            outside = cp.ndarray(3 * slots, cp.int64, module.get_global("openem_outside"))
            outside[...] = cp.asarray([0, 1 << 62, -(1 << 62)] * slots)
            found._modules.append((path.name, outside, kernels))
            found.names |= set(kernels)
            for name, known in kernels.items():
                functions[name] = launcher(name, module.get_function(name), known)
        return functions

    def launcher(kernel, function, known):
        tables = found._tables

        def launch(grid, block, args, **kw):
            found.launched[kernel] = found.launched.get(kernel, 0) + 1
            if len(args) != len(known):
                raise ValueError(f"{kernel} takes {len(known)} arguments and got {len(args)}")
            capturing = cp.cuda.get_current_stream().is_capturing()
            given = []
            for p, a in zip(known, args):
                given.append(a)
                if not p["type"]:
                    continue
                if not isinstance(a, cp.ndarray):
                    found._say(f"{kernel}: {p['name']} is {type(a).__name__}, not an array")
                    given.append(np.int64(0))
                    continue
                address = int(a.data.ptr)
                want = np.dtype(np.uint64 if p["table"] else TYPES[p["type"]])
                if a.dtype != want and a.size > 1:
                    found._say(f"{kernel}: {p['name']} is an array of {a.dtype}, not of {p['type']}")
                if not a.flags.c_contiguous:
                    found._say(f"{kernel}: {p['name']} is not contiguous")
                if capturing:
                    found._captured[int(a.data.mem.ptr)] = f"{kernel} ({p['name']})"
                given.append(np.int64(a.size * a.itemsize // want.itemsize))
                if p["table"]:
                    if address not in tables:
                        each = np.dtype(TYPES[p["type"]]).itemsize
                        with aside:                          # a graph may be recording on the other stream
                            inner = [int(v) for v in cp.asnumpy(a).ravel()]
                            tables[address] = cp.asarray([found._sizes.get(v, 0) // each for v in inner])
                            aside.synchronize()
                        for v in inner:
                            if v not in found._sizes:
                                found._say(f"{kernel}: {p['name']} points at something that is no array")
                        if capturing:
                            found._captured.update(dict.fromkeys(inner, f"{kernel} ({p['name']})"))
                    given.append(tables[address])
            function(grid, block, tuple(given), **kw)
        return launch

    def finished(loop):
        def run(*args, **kw):
            try:
                return loop(*args, **kw)
            finally:
                found._captured.clear()
                found._tables.clear()
        return run

    plain = device.Kernels
    before = [(solver, "_time_loop", solver._time_loop)]
    before += [(m, "Kernels", plain) for name, m in list(sys.modules.items())
               if name.startswith("openem") and getattr(m, "Kernels", None) is plain]
    try:
        for module, name, old in before:
            setattr(module, name, Kernels if name == "Kernels" else finished(old))
        with Memory():
            yield found
        found.collect()
    finally:
        for module, name, old in before:
            setattr(module, name, old)


def main(words=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=("golden", "description"))
    ap.add_argument("what", nargs="?", default="", help="names of golden cases, or a JSON file")
    ap.add_argument("steps", nargs="?", type=int, help="at most so many steps (description)")
    a = ap.parse_args(words)
    bad = 0
    if a.kind == "description":
        from openem import rf, spec
        built = spec.build(json.loads(pathlib.Path(a.what).read_text()))
        sim = built.sim
        if a.steps:
            sim = sim.updated_copy(run_time=min(sim.run_time, a.steps * sim.dt))
        with checking() as found:
            if built.ports:
                rf.solve(sim, built.ports, built.freqs, verbose=False)
            else:
                from openem.nb import backend
                backend.run(sim)
        print(found.report())
        return bool(found.problems)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import golden
    for name in a.what.split(",") if a.what else [case[0] for case in golden.CASES]:
        with checking() as found:
            golden.run("check_bounds", [name])
        print(f"== {name}\n{found.report()}", flush=True)
        bad += bool(found.problems)
    return bool(bad)


if __name__ == "__main__":
    raise SystemExit(main())
