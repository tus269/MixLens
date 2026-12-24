"""Data pipeline: data/raw → pool → features → splits → annotation sheets (SRS §2, §3.3).

Steps, in order; each writes to --work (default data/interim/pipeline, gitignored):

    python scripts/prepare_data.py pool              # load, anonymise, deduplicate → pool.jsonl
    python scripts/prepare_data.py charngram-data    # sentences from the original train files → charngram_input.jsonl
    python scripts/train_charngram.py --corpus data/interim/pipeline/charngram_input.jsonl --out models/charngram.joblib
    python scripts/prepare_data.py features          # real mixlid (needs MIXLID_CHARNGRAM) → pool_mix.jsonl
    python scripts/prepare_data.py split --dry-run   # print supply and annotation workload; a human decides D1–D7
    python scripts/prepare_data.py split             # runs only if configs/split.yaml has decided: true
    python scripts/prepare_data.py export-sentiment  # sentiment annotation sheet for social samples in dev/test
    python scripts/prepare_data.py collect-sentiment --sheet data/interim/pipeline/sentiment_devtest.csv --annotator A1
    python scripts/prepare_data.py finalize          # data/processed/{train,dev,test}.jsonl, *_mix.jsonl, manifest
    python scripts/prepare_data.py lock              # write the test hash to the log (only on request)

`assignment.csv` holds no text. Every file with text is in --work.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import pathlib
import random
import sys
from collections import Counter

import yaml

from mixlens.data.anonymize import anonymize, load_blocklist
from mixlens.data.dedup import near_duplicates
from mixlens.data.features import mix_features, read_mix, write_mix
from mixlens.data.finalize import finalize
from mixlens.data.loaders import load_all
from mixlens.data.lock import hash_file, latest_lock, record_lock
from mixlens.data.manifest import write_manifest
from mixlens.data.schema import Record
from mixlens.data.split import SplitConfig, SplitItem, assign

ANON_ROLES = ("self_collected", "eval_only")
TRAIN_PREFIXES = ("vsfc-train-", "visfd-Train-", "vihsd-train-train-")


# ---------- utilities ----------

def read_ids(path: pathlib.Path) -> set[str]:
    """IDs from a .jsonl file (field id) or a text file (first column, skipping # lines and the header 'id')."""
    path = pathlib.Path(path)
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        if path.suffix == ".jsonl":
            return {json.loads(x)["id"] for x in f if x.strip()}
        out = set()
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            first = s.split("\t")[0].strip()
            if first != "id":
                out.add(first)
        return out


def _meta(input_path: pathlib.Path, seed: int) -> dict:
    from mixlid import api
    return api.run_meta(str(input_path), seed)


def _write_json(path: pathlib.Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def _read_jsonl(path: pathlib.Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def _write_jsonl(path: pathlib.Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _rel(root: pathlib.Path, p: str) -> pathlib.Path:
    q = pathlib.Path(p)
    return q if q.is_absolute() else root / q


def _load_split_cfg(args) -> tuple[dict, SplitConfig]:
    with open(args.split_config, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    root = pathlib.Path(args.root)
    cfg = SplitConfig(seed=raw["seed"], test_size=raw["test_size"], dev_size=raw["dev_size"],
                      bin_shares={str(k): float(v) for k, v in raw["bin_shares"].items()},
                      force_dev=read_ids(_rel(root, raw["force_dev"])),
                      not_test=read_ids(_rel(root, raw["not_test"])),
                      prefer_eval=read_ids(_rel(root, raw["prefer_eval"])),
                      self_collected_train_cmi0_ratio=float(raw["self_collected_train_cmi0_ratio"]),
                      min_high_test=int(raw["min_high_test"]))
    return raw, cfg


def append_deviation(log_path: pathlib.Path, text: str) -> None:
    s = pathlib.Path(log_path).read_text(encoding="utf-8")
    line = f"- {dt.date.today().isoformat()} · deviation · plan=vi-en-codemix-cmi · {text}\n"
    marker = "\n## Results"
    if marker not in s:
        raise SystemExit(f"No Results section in {log_path}")
    head, tail = s.split(marker, 1)
    s = head.rstrip("\n") + "\n" + line + marker + tail
    pathlib.Path(log_path).write_text(s, encoding="utf-8", newline="\n")


# ---------- steps ----------

def cmd_pool(args, **_) -> int:
    root, work = pathlib.Path(args.root), pathlib.Path(args.work)
    recs, meta = load_all(pathlib.Path(args.sources), root)
    roles = {r.source: meta[r.source]["role"] for r in recs}
    block = load_blocklist(pathlib.Path(args.blocklist)) if args.blocklist else frozenset()
    for r in recs:
        if roles[r.source] in ANON_ROLES:
            r.text = anonymize(r.text, block)
    protected: set[str] = set()
    raw, _ = _load_split_cfg(args)
    if raw.get("protect_in_dedup", True):
        for key in ("force_dev", "not_test", "prefer_eval"):
            protected |= read_ids(_rel(root, raw[key]))
    res = near_duplicates(recs, protected=protected, seed=raw["seed"])
    keep_ids = {r.id for r in res.keep}
    all_ids = {r.id for r in recs}
    missing = sorted(i for i in protected if i not in all_ids)
    lost = sorted(i for i in protected if i not in keep_ids and i not in missing)
    _write_jsonl(work / "pool.jsonl", ({**r.to_json(), "role": roles[r.source]}
                                       for r in sorted(res.keep, key=lambda r: r.id)))
    with (work / "dedup_conflicts.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["kept", "dropped", "kept_label", "dropped_label", "jaccard"])
        w.writeheader()
        w.writerows(res.conflicts)
    with (work / "dedup_dropped.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dropped", "kept", "jaccard"])
        w.writerows(res.dropped)
    src = {r.id: r.source for r in recs}
    dropped_by = Counter(src[d] for d, _, _ in res.dropped)
    summary = {"sources": meta, "n_loaded": len(recs), "n_kept": len(res.keep),
               "dedup_dropped_by_source": dict(dropped_by), "n_conflicts": len(res.conflicts),
               "protected_missing_from_sources": missing, "protected_lost_in_dedup": lost,
               "meta": _meta(pathlib.Path(args.sources), raw["seed"])}
    _write_json(work / "pool_meta.json", summary)
    print(f"pool: {len(recs)} loaded, {len(res.keep)} kept, {len(res.dropped)} duplicates, {len(res.conflicts)} label conflicts")
    for s, m in meta.items():
        print(f"  {s:<10} read {m['n_read']:>6}  dropped without label {m['dropped_no_label']:>6}  "
              f"duplicates {dropped_by.get(s, 0):>5}")
    if missing:
        print(f"WARNING: {len(missing)} protected IDs are not in the sources, for example {missing[:3]}")
    return 0


def cmd_charngram_data(args, **_) -> int:
    work = pathlib.Path(args.work)
    prefixes = tuple(args.train_prefixes or TRAIN_PREFIXES)
    rows = [{"id": r["id"], "text": r["text"], "split": "train"}
            for r in _read_jsonl(work / "pool.jsonl") if r["id"].startswith(prefixes)]
    _write_jsonl(work / "charngram_input.jsonl", rows)
    print(f"charngram-data: {len(rows)} sentences from the original train files ({', '.join(prefixes)})")
    return 0


def cmd_features(args, tagger=None, metrics=None, **_) -> int:
    work = pathlib.Path(args.work)
    if tagger is None:
        from mixlid import api
        tagger = api.default_tagger(require_charngram=True)
    if metrics is None:
        import mixlid.metrics as metrics
    pool = [Record(**{k: v for k, v in r.items() if k != "role"}) for r in _read_jsonl(work / "pool.jsonl")]
    feats = mix_features(pool, tagger, metrics)
    write_mix(work / "pool_mix.jsonl", feats, [r.id for r in pool])
    _write_json(work / "features_meta.json", {"n": len(feats), "meta": _meta(work / "pool.jsonl", args.seed)})
    print(f"features: {len(feats)} samples")
    return 0


def _items(work: pathlib.Path) -> tuple[list[SplitItem], dict[str, dict]]:
    pool = {r["id"]: r for r in _read_jsonl(work / "pool.jsonl")}
    mix = read_mix(work / "pool_mix.jsonl")
    items = [SplitItem(i, r["source"], r["domain"], r["role"], float(mix[i]["cmi"])) for i, r in sorted(pool.items())]
    return items, pool


def cmd_split(args, **_) -> int:
    work = pathlib.Path(args.work)
    raw, cfg = _load_split_cfg(args)
    items, pool = _items(work)
    a = assign(items, cfg)
    dom = {p.id: p.domain for p in items}
    bins_order = list(dict.fromkeys(a.bins[p.id] for p in sorted(items, key=lambda p: p.cmi)))
    print(f"{'split':<6} {'bin':<6} " + " ".join(f"{d:>10}" for d in sorted(set(dom.values()))))
    for s in ("test", "dev", "train", "unused"):
        for b in bins_order:
            c = Counter(dom[i] for i, v in a.split.items() if v == s and a.bins[i] == b)
            print(f"{s:<6} {b:<6} " + " ".join(f"{c.get(d, 0):>10}" for d in sorted(set(dom.values()))))
    supply = Counter((a.bins[p.id], p.domain) for p in items)
    print("supply (bin, domain): " + ", ".join(f"{k[0]}/{k[1]}={v}" for k, v in sorted(supply.items())))
    need = sum(1 for i, v in a.split.items() if v in ("dev", "test") and pool[i]["role"] != "labelled"
               and i not in cfg.prefer_eval)
    print(f"test CMI > 20: {a.n_high_test}; high bins merged: {a.merged_bins}; quota shortfalls: {a.shortfalls}")
    print(f"social samples in dev/test that need human sentiment labels: {need}")
    if args.dry_run:
        return 0
    if not raw.get("decided", False):
        print("Stopped: configs/split.yaml has decided: false. Decide D1–D7, log the decision, set decided: true.")
        return 2
    with (work / "assignment.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "source", "domain", "cmi_bin", "split"])
        for p in items:
            w.writerow([p.id, p.source, p.domain, a.bins[p.id], a.split[p.id]])
    _write_json(work / "split_meta.json", {
        "counts": dict(Counter(a.split.values())), "n_high_test": a.n_high_test, "merged_bins": a.merged_bins,
        "shortfalls": a.shortfalls, "quota_table": a.quota_table, "human_labels_needed": need,
        "config": raw, "meta": _meta(work / "pool_mix.jsonl", cfg.seed)})
    if a.merged_bins:
        msg = (f"FR-DATA-4: test has {a.n_high_test} samples with CMI > 20 (< {cfg.min_high_test}); "
               "the two highest CMI bins were merged into >20 automatically by prepare_data.py split.")
        print("WARNING: " + msg)
        append_deviation(pathlib.Path(args.log), msg)
    print(f"split: ghi {work / 'assignment.csv'}")
    return 0


def cmd_export_sentiment(args, **_) -> int:
    work = pathlib.Path(args.work)
    pool = {r["id"]: r for r in _read_jsonl(work / "pool.jsonl")}
    with open(work / "assignment.csv", encoding="utf-8") as f:
        split = {r["id"]: r["split"] for r in csv.DictReader(f)}
    done = read_ids(pathlib.Path(args.gold))
    ids = sorted(i for i, s in split.items() if s in ("dev", "test") and pool[i]["role"] != "labelled"
                 and i not in done)
    random.Random(args.seed).shuffle(ids)   # if annotation stops early, the labelled part is still a random sample (D5)
    out = pathlib.Path(args.out or work / "sentiment_devtest.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "label", "note"])
        w.writeheader()
        for i in ids:
            w.writerow({"id": i, "text": pool[i]["text"], "label": "", "note": ""})
    print(f"export-sentiment: {len(ids)} comments → {out} (not committed)")
    return 0


SENT_CODES = {"positive": "positive", "pos": "positive", "negative": "negative", "neg": "negative",
              "neutral": "neutral", "neu": "neutral"}


def cmd_collect_sentiment(args, **_) -> int:
    gold_path = pathlib.Path(args.gold)
    gold = _read_jsonl(gold_path) if gold_path.exists() else []
    have = {(g["id"], g.get("annotator", "A1")): g["label"] for g in gold}
    with open(args.sheet, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    new, errors = [], []
    for r in rows:
        raw = (r.get("label") or "").strip().lower()
        if not raw:
            continue
        lab = SENT_CODES.get(raw)
        if lab is None:
            errors.append(f"{r['id']}: invalid label {raw!r}")
            continue
        old = have.get((r["id"], args.annotator))
        if old is not None and old != lab:
            errors.append(f"{r['id']}: already labelled {old}, the sheet says {lab}")
            continue
        if old is None:
            new.append({"id": r["id"], "label": lab, "annotator": args.annotator, "note": (r.get("note") or "").strip()})
            have[(r["id"], args.annotator)] = lab
    for e in errors[:30]:
        print(e)
    if errors:
        print(f"Stopped: {len(errors)} errors, nothing written.")
        return 1
    _write_jsonl(gold_path, gold + new)
    empty = sum(1 for r in rows if not (r.get("label") or "").strip())
    print(f"collect-sentiment: added {len(new)} labels ({args.annotator}); {empty} comments still empty → {gold_path}")
    return 0


def cmd_finalize(args, **_) -> int:
    work, root = pathlib.Path(args.work), pathlib.Path(args.root)
    raw, cfg = _load_split_cfg(args)
    pool = {r["id"]: r for r in _read_jsonl(work / "pool.jsonl")}
    with open(work / "assignment.csv", encoding="utf-8") as f:
        split = {r["id"]: r["split"] for r in csv.DictReader(f)}
    gold_path = pathlib.Path(args.gold)
    human = {g["id"]: g["label"] for g in (_read_jsonl(gold_path) if gold_path.exists() else [])
             if g.get("annotator", "A1") == "A1"}
    llm_path = pathlib.Path(args.llm)
    llm = {r["id"]: r["label"] for r in (_read_jsonl(llm_path) if llm_path.exists() else [])
           if int(r.get("run", 1)) == 1 and r.get("label")}
    out, report = finalize(pool, split, human, llm, cfg.force_dev, cfg.not_test)
    mix = read_mix(work / "pool_mix.jsonl")
    od = pathlib.Path(args.out_dir)
    for s, recs in out.items():
        _write_jsonl(od / f"{s}.jsonl", (r.to_json() for r in recs))
        write_mix(od / f"{s}_mix.jsonl", mix, [r.id for r in recs])
    write_manifest(pathlib.Path(args.manifest), out, mix)
    report["n_high_test"] = sum(1 for r in out["test"] if mix[r.id]["cmi"] > 20)
    report["meta"] = _meta(work / "assignment.csv", cfg.seed)
    _write_json(work / "finalize_report.json", report)
    print(f"finalize: {report['counts']}; dropped without label {report['dropped_unlabelled']}; "
          f"test CMI > 20: {report['n_high_test']}")
    return 0


def cmd_lock(args, **_) -> int:
    log = pathlib.Path(args.log)
    if latest_lock(log) is not None:
        print("Stopped: the log already has a lock line. Re-locking the test set is a deviation; a human must decide and log it.")
        return 2
    test = pathlib.Path(args.test)
    sha = hash_file(test)
    n = len(_read_jsonl(test))
    record_lock(log, sha, n)
    print(f"lock: test_sha256={sha} n={n} → {log}")
    return 0


COMMANDS = {"pool": cmd_pool, "charngram-data": cmd_charngram_data, "features": cmd_features,
            "split": cmd_split, "export-sentiment": cmd_export_sentiment,
            "collect-sentiment": cmd_collect_sentiment, "finalize": cmd_finalize, "lock": cmd_lock}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in COMMANDS:
        s = sub.add_parser(name)
        s.add_argument("--root", default=".")
        s.add_argument("--sources", default="configs/sources.yaml")
        s.add_argument("--work", default="data/interim/pipeline")
        s.add_argument("--split-config", default="configs/split.yaml")
        s.add_argument("--blocklist", default="configs/pii_blocklist.txt")
        s.add_argument("--log", default="knowledge/_meta/log.md")
        s.add_argument("--seed", type=int, default=2027)
        if name == "charngram-data":
            s.add_argument("--train-prefixes", nargs="*")
        if name == "split":
            s.add_argument("--dry-run", action="store_true")
        if name in ("export-sentiment", "collect-sentiment", "finalize"):
            s.add_argument("--gold", default="annotation/sentiment_gold.jsonl")
        if name == "export-sentiment":
            s.add_argument("--out")
        if name == "collect-sentiment":
            s.add_argument("--sheet", required=True)
            s.add_argument("--annotator", required=True)
        if name == "finalize":
            s.add_argument("--llm", default="results/llm_labels/train.jsonl")
            s.add_argument("--out-dir", default="data/processed")
            s.add_argument("--manifest", default="data/manifest.csv")
        if name == "lock":
            s.add_argument("--test", default="data/processed/test.jsonl")
    return ap


def main(argv: list[str] | None = None, tagger=None, metrics=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    return COMMANDS[args.cmd](args, tagger=tagger, metrics=metrics)


if __name__ == "__main__":
    raise SystemExit(main())
