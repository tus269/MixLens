"""Sample records (SRS §4.1) and CMI bins (FR-DATA-4)."""
from __future__ import annotations

from dataclasses import asdict, dataclass

CMI_BINS = ("0", "0-10", "10-20", "20-30", ">30")
LABELS = ("negative", "neutral", "positive")


def cmi_bin(x: float) -> str:
    """CMI bin, right-closed: 10 is in "0-10", 30 is in "20-30"."""
    if x <= 0:
        return "0"
    if x <= 10:
        return "0-10"
    if x <= 20:
        return "10-20"
    if x <= 30:
        return "20-30"
    return ">30"


@dataclass
class Record:
    id: str
    text: str
    label: str | None
    domain: str
    source: str
    license: str
    redistributable: bool
    commercial_ok: bool
    label_origin: str | None = None
    split: str | None = None

    def to_json(self) -> dict:
        return asdict(self)
