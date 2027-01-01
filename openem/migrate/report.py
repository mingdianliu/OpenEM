# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""What became of every feature of a project that was read."""

from __future__ import annotations

from dataclasses import dataclass, field

CONVERTED, CHANGED, LEFT_OUT, NOT_SUPPORTED = (
    "converted",
    "converted with a change",
    "left out",
    "not supported",
)


@dataclass
class Report:
    """One entry per feature, as ``(feature, what became of it, in which way)``, and remarks on the whole."""
    entries: list = field(default_factory=list)
    remarks: list = field(default_factory=list)

    def add(self, what: str, became: str, how: str = "") -> None:
        if (what, became, how) not in self.entries:
            self.entries.append((what, became, how))

    def converted(self, what: str, how: str = "") -> None:
        self.add(what, CONVERTED, how)

    def changed(self, what: str, how: str) -> None:
        self.add(what, CHANGED, how)

    def left_out(self, what: str, how: str) -> None:
        self.add(what, LEFT_OUT, how)

    def refused(self, what: str, how: str) -> None:
        self.add(what, NOT_SUPPORTED, how)

    def remark(self, text: str) -> None:
        if text not in self.remarks:
            self.remarks.append(text)

    @property
    def missing(self) -> list:
        """The entries that are not supported."""
        return [e for e in self.entries if e[1] == NOT_SUPPORTED]

    def markdown(self) -> str:
        """The report for a chat or a web page: what needs a look with its reasons, the long ones cut, and what was
        taken over as it is by its names."""
        def one(text, most=400):
            text = " ".join(str(text).split())
            return text if len(text) <= most else text[:most] + " ..."
        parts = []
        for became in (NOT_SUPPORTED, CHANGED, LEFT_OUT):
            rows = [f"- `{one(what)}`" + (f": {one(how)}" if how else "") for what, b, how in self.entries if b == became]
            if rows:
                parts.append(f"**{became.capitalize()}**\n\n" + "\n".join(rows))
        same = [f"`{one(what)}`" for what, b, _ in self.entries if b == CONVERTED]
        if same:
            parts.append(f"**{CONVERTED.capitalize()}**\n\n" + ", ".join(same))
        if self.remarks:
            parts.append("**Notes**\n\n" + "\n".join(f"- {one(r, 800)}" for r in self.remarks))
        return "\n\n".join(parts)

    def __str__(self) -> str:
        lines = []
        for became in (NOT_SUPPORTED, CHANGED, CONVERTED, LEFT_OUT):
            rows = [(what, how) for what, b, how in self.entries if b == became]
            if rows:
                lines.append(f"{became} ({len(rows)}):")
                lines += [f"  {what}" + (f": {how}" if how else "") for what, how in rows]
        return "\n".join(lines + [f"note: {r}" for r in self.remarks])


class NotSupported(NotImplementedError):
    """A project with features that OpenEM cannot take over. ``report`` tells about all of them."""

    def __init__(self, report: Report):
        self.report = report
        rows = [f"{what}: {how}" if how else what for what, _, how in report.missing]
        super().__init__(
            "not supported: " + "; ".join(rows) + ". To get a description without them, ask for a "
            "partial conversion (partial=True, or --partial)"
        )
