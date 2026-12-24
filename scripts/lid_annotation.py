"""Prepare and collect the language annotation for the LID gold set (plan Task 4, SRS §4.4).

Three commands:

    # 1. Draw 500 sentences (125 per source), stratified by the pilot v0 CMI bin, and build the annotation sheet
    python scripts/lid_annotation.py sample

    # 2. Read the annotated sheet, check it, write the gold set (with text, gitignored) and a labels-only copy (committed)
    python scripts/lid_annotation.py collect --sheet data/interim/annotation/lid_A1.csv --annotator A1

    # 3. Compute kappa between A1 and A2 on the 100 overlapping sentences
    python scripts/lid_annotation.py kappa

Sentences come only from the original train/dev files of VSFC, ViSFD and ViHSD and from VietMix (used for dev/test only).
Every sentence in `annotation/lid_gold_ids.txt` must be assigned to train or dev when splitting in
Task 5, so that the LID gold set never comes from test (SRS FR-DATA-5). `mixlid` labels are not pre-filled;
only `univ` is, for non-word tokens (rule A.3.1, fully determined by the token type).
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import random
import sys
from collections import defaultdict
from typing import Callable, Iterable, Iterator

from mixlid.normalize import nfc
from mixlid.tokenize import tokenize

BINS = (">20", "10-20", "0-10", "0")            # priority when filling a quota
WEIGHTS = {">20": 0.20, "10-20": 0.32, "0-10": 0.36, "0": 0.12}
COLUMNS = ["sid", "i", "token", "kind", "lang", "note", "start", "end", "sentence"]
LABELS = {"v": "vi", "vi": "vi", "e": "en", "en": "en", "u": "univ", "univ": "univ", "k": "unk", "unk": "unk"}

# (source, file, text column, pilot ID prefix). ID = f"{prefix}-{file name}-{line number}", matching pilot_cmi.py.
SOURCES = [
    ("vsfc", "data/raw/vsfc/train.jsonl", "sentence", "vsfc"),
    ("vsfc", "data/raw/vsfc/validation.jsonl", "sentence", "vsfc"),
    ("visfd", "data/raw/visfd/Train.csv", "comment", "visfd"),
    ("visfd", "data/raw/visfd/Dev.csv", "comment", "visfd"),
    ("vihsd", "data/raw/vihsd/train.csv", "free_text", "vihsd-train"),
    ("vihsd", "data/raw/vihsd/dev.csv", "free_text", "vihsd-dev"),
    ("vietmix", "data/raw/vietmix/vietmix_test_set.jsonl", "vi", "vietmix"),
]
PILOT_CSVS = ["results/pilot/cmi_distribution.csv", "results/pilot/cmi_distribution_selfcollect.csv"]


# ---------- binning and allocation ----------

def cmi_bin(x: float) -> str:
    if x <= 0:
        return "0"
    if x <= 10:
        return "0-10"
    if x <= 20:
        return "10-20"
    return ">20"


def allocate(available: dict[str, int], total: int) -> dict[str, int]:
    """Quotas from WEIGHTS (largest remainder); a shortfall in one bin is filled from the next in BINS order."""
    raw = {b: total * WEIGHTS[b] for b in BINS}
    q = {b: int(raw[b]) for b in BINS}
    for b in sorted(BINS, key=lambda b: (-(raw[b] - q[b]), BINS.index(b)))[: total - sum(q.values())]:
        q[b] += 1
    out, carry = {}, 0
    for b in BINS:
        want = q[b] + carry
        out[b] = min(want, available.get(b, 0))
        carry = want - out[b]
    for b in BINS:
        if carry == 0:
            break
        extra = min(carry, available.get(b, 0) - out[b])
        out[b] += extra
        carry -= extra
    return out


# ---------- sampling ----------

def select(pool: Iterable[dict], per_source: int, seed: int, max_tokens: int) -> list[dict]:
    seen: set[str] = set()
    groups: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in pool:
        text = nfc(row["text"]).strip()
        toks = tokenize(text)
        if text in seen or len(toks) > max_tokens or not any(t.kind == "word" for t in toks):
            continue
        seen.add(text)
        b = cmi_bin(float(row["cmi_low"]))
        groups[row["source"]][b].append({"id": row["id"], "source": row["source"], "text": text,
                                         "cmi_bin": b, "overlap": False})
    rng = random.Random(seed)
    out: list[dict] = []
    for src in sorted(groups):
        quota = allocate({b: len(v) for b, v in groups[src].items()}, per_source)
        for b in BINS:
            cands = sorted(groups[src].get(b, []), key=lambda r: r["id"])
            out.extend(rng.sample(cands, quota[b]))
    rng.shuffle(out)
    return out


def pick_overlap(selected: list[dict], per_source: int, seed: int) -> set[str]:
    rng = random.Random(seed + 1)
    by_src: dict[str, list[str]] = defaultdict(list)
    for r in selected:
        by_src[r["source"]].append(r["id"])
    out: set[str] = set()
    for src in sorted(by_src):
        ids = sorted(by_src[src])
        out.update(rng.sample(ids, min(per_source, len(ids))))
    return out


# ---------- annotation sheet ----------

def _cell(s: str) -> str:
    return "'" + s if s[:1] in ("=", "+", "-", "@") else s   # keeps Excel from reading it as a formula


def sheet_rows(item: dict) -> list[dict]:
    rows = []
    for i, t in enumerate(tokenize(item["text"])):
        rows.append({"sid": item["id"], "i": i, "token": _cell(t.text), "kind": t.kind,
                     "lang": "" if t.kind == "word" else "univ", "note": "",
                     "start": t.start, "end": t.end, "sentence": _cell(item["text"]) if i == 0 else ""})
    return rows


def write_sheet(path: pathlib.Path, items: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for n, item in enumerate(items):
            if n:
                w.writerow({})   # blank row between sentences
            w.writerows(sheet_rows(item))


def read_sheet(path: pathlib.Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [{k: (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(f) if (r.get("sid") or "").strip()]


def normalize_label(raw: str) -> str:
    key = (raw or "").strip().lower()
    if key not in LABELS:
        raise ValueError(f"invalid label: {raw!r}")
    return LABELS[key]


def collect(sample: list[dict], rows: list[dict], annotator: str,
            allow_partial: bool = False) -> tuple[list[dict], list[str]]:
    by_sid: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_sid[r["sid"]].append(r)
    known = {s["id"] for s in sample}
    errors = [f"{sid}: not in the sample" for sid in by_sid if sid not in known]
    gold = []
    for item in sample:
        sid, toks = item["id"], tokenize(item["text"])
        rs = sorted(by_sid.get(sid, []), key=lambda r: int(r["i"]))
        if not rs:
            errors.append(f"{sid}: sentence missing from the sheet")
            continue
        if [(int(r["start"]), int(r["end"])) for r in rs] != [(t.start, t.end) for t in toks]:
            errors.append(f"{sid}: offsets do not match tokenize (do not add or delete token rows)")
            continue
        out, bad, notes = [], False, []
        for r, t in zip(rs, toks):
            try:
                out.append({"text": t.text, "start": t.start, "end": t.end, "lang": normalize_label(r["lang"])})
            except ValueError:
                errors.append(f"{sid} token {r['i']} ({t.text}): label {r['lang']!r} is missing or invalid")
                bad = True
            if r.get("note"):
                notes.append(f"{r['i']}:{r['note']}")
        if not bad:
            gold.append({"id": sid, "text": item["text"], "tokens": out, "annotator": annotator,
                         "note": "; ".join(notes)})
    if errors and not allow_partial:
        return [], errors
    return gold, errors


def labels_only(g: dict) -> dict:
    return {"id": g["id"], "annotator": g["annotator"],
            "tokens": [{"start": t["start"], "end": t["end"], "lang": t["lang"]} for t in g["tokens"]],
            "note": g.get("note", "")}


# ---------- kappa ----------

def _is_word(g: dict, t: dict) -> bool:
    spans = {(x.start, x.end) for x in tokenize(g["text"]) if x.kind == "word"}
    return (t["start"], t["end"]) in spans


def _stats(a: list[str], b: list[str]) -> dict:
    from sklearn.metrics import cohen_kappa_score
    n = len(a)
    agree = sum(x == y for x, y in zip(a, b)) / n if n else 0.0
    if n == 0:
        k = float("nan")
    elif agree == 1.0:
        k = 1.0
    else:
        k = float(cohen_kappa_score(a, b))
    return {"n": n, "agreement": agree, "kappa": k}


def kappa(a1: list[dict], a2: list[dict], word_mask: Callable[[dict, dict], bool] = _is_word) -> dict:
    b_by = {g["id"]: g for g in a2}
    la_all, lb_all, la_w, lb_w = [], [], [], []
    n_sent = n_span_mismatch = 0
    for g in a1:
        h = b_by.get(g["id"])
        if h is None:
            continue
        n_sent += 1
        hb = {(t["start"], t["end"]): t["lang"] for t in h["tokens"]}
        for t in g["tokens"]:
            other = hb.get((t["start"], t["end"]))
            if other is None:
                n_span_mismatch += 1
                continue
            la_all.append(t["lang"])
            lb_all.append(other)
            if word_mask(g, t):
                la_w.append(t["lang"])
                lb_w.append(other)
    conf: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for x, y in zip(la_w, lb_w):
        conf[x][y] += 1
    return {"n_sentences": n_sent, "n_span_mismatch": n_span_mismatch,
            "all_tokens": _stats(la_all, lb_all), "word_tokens": _stats(la_w, lb_w),
            "confusion": {x: dict(v) for x, v in conf.items()}}


# ---------- I/O ----------

def _read_rows(path: pathlib.Path, field: str, prefix: str) -> Iterator[tuple[str, str]]:
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for i, row in enumerate(json.loads(line) for line in f if line.strip()):
                yield f"{prefix}-{path.stem}-{i}", str(row[field])
    else:
        with path.open(encoding="utf-8-sig", newline="") as f:
            for i, row in enumerate(csv.DictReader(f)):
                yield f"{prefix}-{path.stem}-{i}", str(row[field])


def _load_pool() -> list[dict]:
    cmi: dict[str, float] = {}
    for p in PILOT_CSVS:
        with open(p, encoding="utf-8") as f:
            cmi.update({r["id"]: float(r["cmi_low"]) for r in csv.DictReader(f)})
    pool = []
    for source, path, field, prefix in SOURCES:
        for sid, text in _read_rows(pathlib.Path(path), field, prefix):
            if sid not in cmi:
                raise SystemExit(f"ID {sid} is not in the pilot CSV; check the numbering")
            pool.append({"id": sid, "source": source, "text": text, "cmi_low": cmi[sid]})
    return pool


def _read_jsonl(path: pathlib.Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: pathlib.Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def cmd_sample(args) -> int:
    sel = select(_load_pool(), args.per_source, args.seed, args.max_tokens)
    ov = pick_overlap(sel, args.overlap_per_source, args.seed)
    for r in sel:
        r["overlap"] = r["id"] in ov
    out = pathlib.Path(args.out_dir)
    _write_jsonl(out / "lid_sample.jsonl", sel)
    write_sheet(out / "lid_A1.csv", sel)
    write_sheet(out / "lid_A2.csv", [r for r in sel if r["overlap"]])
    ids = pathlib.Path(args.ids_out)
    ids.parent.mkdir(parents=True, exist_ok=True)
    with ids.open("w", encoding="utf-8", newline="\n") as f:
        f.write("# LID gold set: every ID below must go to train or dev in Task 5 (SRS FR-DATA-5).\n")
        f.write(f"# seed={args.seed} per_source={args.per_source} max_tokens={args.max_tokens}\n")
        f.write("id\tsource\tcmi_bin\toverlap\n")
        for r in sorted(sel, key=lambda r: r["id"]):
            f.write(f"{r['id']}\t{r['source']}\t{r['cmi_bin']}\t{int(r['overlap'])}\n")
    # Summary: counts only, no text.
    print(f"{'source':<8} " + " ".join(f"{b:>6}" for b in BINS) + "  total  word_tokens  overlap")
    for src in sorted({r["source"] for r in sel}):
        rs = [r for r in sel if r["source"] == src]
        nw = sum(sum(t.kind == "word" for t in tokenize(r["text"])) for r in rs)
        print(f"{src:<8} " + " ".join(f"{sum(r['cmi_bin'] == b for r in rs):>6}" for b in BINS)
              + f"  {len(rs):>4}  {nw:>9}  {sum(r['overlap'] for r in rs):>9}")
    return 0


def cmd_collect(args) -> int:
    sample = _read_jsonl(pathlib.Path(args.sample))
    rows = read_sheet(pathlib.Path(args.sheet))
    if args.annotator != "A1":
        keep = {r["sid"] for r in rows}
        sample = [s for s in sample if s["id"] in keep]
    gold, errors = collect(sample, rows, args.annotator, allow_partial=args.allow_partial)
    for e in errors[:30]:
        print(e)
    if len(errors) > 30:
        print(f"... and {len(errors) - 30} more errors")
    if errors and not args.allow_partial:
        print(f"Stopped: {len(errors)} errors. Fix the sheet and rerun (or use --allow-partial).")
        return 1
    out = pathlib.Path(args.out or ("annotation/lid_gold.jsonl" if args.annotator == "A1"
                                    else f"data/interim/annotation/lid_gold_{args.annotator}.jsonl"))
    lab = pathlib.Path(args.labels_out or ("annotation/lid_gold_labels.jsonl" if args.annotator == "A1"
                                           else f"annotation/lid_gold_{args.annotator}_labels.jsonl"))
    _write_jsonl(out, gold)
    _write_jsonl(lab, (labels_only(g) for g in gold))
    print(f"Wrote {len(gold)} sentences: {out} (with text, not committed) and {lab} (labels only)")
    return 0


def cmd_kappa(args) -> int:
    from mixlid import api
    res = kappa(_read_jsonl(pathlib.Path(args.a1)), _read_jsonl(pathlib.Path(args.a2)))
    res["meta"] = api.run_meta(args.a2, args.seed)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    w = res["word_tokens"]
    print(f"{res['n_sentences']} sentences, {w['n']} word tokens: agreement {w['agreement']:.3f}, kappa {w['kappa']:.3f} -> {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--per-source", type=int, default=125)
    s.add_argument("--overlap-per-source", type=int, default=25)
    s.add_argument("--max-tokens", type=int, default=60)
    s.add_argument("--seed", type=int, default=2027)
    s.add_argument("--out-dir", default="data/interim/annotation")
    s.add_argument("--ids-out", default="annotation/lid_gold_ids.txt")
    c = sub.add_parser("collect")
    c.add_argument("--sheet", required=True)
    c.add_argument("--annotator", required=True)
    c.add_argument("--sample", default="data/interim/annotation/lid_sample.jsonl")
    c.add_argument("--out")
    c.add_argument("--labels-out")
    c.add_argument("--allow-partial", action="store_true")
    k = sub.add_parser("kappa")
    k.add_argument("--a1", default="annotation/lid_gold.jsonl")
    k.add_argument("--a2", default="data/interim/annotation/lid_gold_A2.jsonl")
    k.add_argument("--out", default="results/lid/kappa_lid.json")
    k.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args(argv)
    return {"sample": cmd_sample, "collect": cmd_collect, "kappa": cmd_kappa}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
