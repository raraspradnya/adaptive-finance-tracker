"""Local server for the prototype UI: the frozen model plus the continual-learning memory.

Serves prototype/index.html and a small JSON API:
    GET  /api/init               categories, monthly files, the months already reviewed; also
                                 resets memory to its state after those months
    GET  /api/statement?month=N  that month's transactions, labeled by memory or the frozen model
    POST /api/review             the user's final labels for that month; reviewed rows go into memory

The memory uses the final setup chosen in the experiments (results/exp3/chosen.json): store rows
the user corrected or answered, read by similarity vote, hold at most 30 rows with merging.

Months before SEEDED_MONTHS count as already reviewed: the UI starts with their totals (using the
user's own labels), and memory starts as it would be after reviewing them, the same way the
experiments replay a year. The user uploads the remaining months one at a time.

Run:  python src/server.py   then open http://127.0.0.1:8290
      python src/server.py --start-month 11   starts with January to October reviewed (the demo)
Only listens on this computer. Memory lives in this process and resets when the page reloads.
"""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from frozen_base import FrozenModel
from memory import Config, Memory, decide, should_store, source_of, store
from simulation import load_transactions

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "prototype" / "index.html"
HOST, PORT = "127.0.0.1", 8290
SEEDED_MONTHS = 6                      # January to June start out reviewed (--start-month changes it)
NON_SPENDING = ["Income", "Transfer"]  # shown in review, left out of spending and budgets
MONTH_ABBR = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

CONFIG = Config(**json.loads((ROOT / "results" / "exp3" / "chosen.json").read_text()))

txns = load_transactions(ROOT / "data" / "transactions_2026.csv")
print("Loading the frozen model...")
model = FrozenModel()

lock = threading.Lock()
memory = Memory()
rng = np.random.default_rng(CONFIG.seed)
shown = {}   # month -> {row index: (Decision, embedding)} for the statement under review


def encode(rows):
    """The frozen model on the same text the experiments use: cleaned description + note."""
    labels, confs, emb = model.encode(list(rows["text"]))
    return labels, confs, emb


def label_month(rows, labels, confs, emb):
    """Decide every row of a month with the memory as it is now (before this month is stored)."""
    return {
        i: (decide(emb[j], rows.at[i, "date"], labels[j], float(confs[j]), memory, CONFIG), emb[j])
        for j, i in enumerate(rows.index)
    }


def store_month(rows, decided, final_labels):
    """Write a reviewed month into memory, per the storage policy. Returns rows stored."""
    stored = 0
    for i in rows.index:
        decision, emb = decided[i]
        final = final_labels[i]
        source = source_of(decision, final)
        if should_store(source, CONFIG):
            store(memory, int(rows.at[i, "txn_id"]), rows.at[i, "date"], final, source, emb, CONFIG, rng)
            stored += 1
    return stored


_seed_outputs = {}   # month -> frozen outputs for the seeded months, computed once


def reset_memory():
    """Memory as it would be after the user reviewed January to June (the true labels)."""
    global memory, rng
    memory, rng = Memory(), np.random.default_rng(CONFIG.seed)
    shown.clear()
    for month in range(1, SEEDED_MONTHS + 1):
        rows = txns[txns["month"] == month]
        if month not in _seed_outputs:
            _seed_outputs[month] = encode(rows)
        decided = label_month(rows, *_seed_outputs[month])
        store_month(rows, decided, rows["true_category"].to_dict())


def init_payload():
    with lock:
        reset_memory()
        size = len(memory)
    seeded = txns[txns["month"] <= SEEDED_MONTHS]
    seeded = seeded[~seeded["true_category"].isin(NON_SPENDING)]
    spend = {
        cat: [round(-float(group.loc[group["month"] == m, "amount"].sum()), 2) + 0.0 for m in range(1, SEEDED_MONTHS + 1)]
        for cat, group in seeded.groupby("true_category")
    }
    return {
        "categories": model.categories,
        "nonSpending": NON_SPENDING,
        "customCategories": sorted(set(spend) - set(model.categories)),  # categories this user made themselves
        "seeded": SEEDED_MONTHS,
        "spend": spend,
        "memorySize": size,
        "files": [
            {"m": m - 1, "file": f"{'chase' if m < 10 else 'bofa'}_{MONTH_ABBR[m - 1]}_2026.csv", "n": int((txns["month"] == m).sum())}
            for m in range(1, 13)
        ],
    }


def statement_payload(month):
    rows = txns[txns["month"] == month]
    labels, confs, emb = encode(rows)   # the frozen model, run live on this upload
    with lock:
        decided = label_month(rows, labels, confs, emb)
        shown[month] = decided
    out = []
    for j, i in enumerate(rows.index):
        d = decided[i][0]
        r = rows.loc[i]
        out.append({
            "txnId": int(r.txn_id),
            "date": r.date.strftime("%b %d"),
            "raw": r.description,
            "note": r.note,
            "amt": abs(float(r.amount)),
            "credit": bool(r.amount > 0),
            "label": d.label,          # what the user sees: memory's label, or the frozen one
            "base": labels[j],         # the frozen model's own label
            "conf": float(confs[j]),
            "flagged": bool(d.flagged),
            "path": d.path,            # "memory" or "frozen"
        })
    return out


def review_payload(body):
    month = int(body["month"])
    finals = {int(r["txnId"]): str(r["label"]) for r in body["rows"]}
    rows = txns[txns["month"] == month]
    with lock:
        if month not in shown:
            raise ValueError("that month has not been uploaded, or was already saved")
        decided = shown.pop(month)
        final_labels = {i: finals.get(int(rows.at[i, "txn_id"]), decided[i][0].label) for i in rows.index}
        stored = store_month(rows, decided, final_labels)
        return {"stored": stored, "memorySize": len(memory)}


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, body, content_type):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, obj, status=200):
        self._send(status, json.dumps(obj), "application/json")

    def do_GET(self):
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/init":
            self._json(init_payload())
        elif url.path == "/api/statement":
            try:
                month = int(parse_qs(url.query)["month"][0])
                assert 1 <= month <= 12
            except (KeyError, ValueError, AssertionError):
                return self._json({"error": "month must be 1-12"}, 400)
            self._json(statement_payload(month))
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if urlparse(self.path).path != "/api/review":
            return self._json({"error": "not found"}, 404)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            self._json(review_payload(body))
        except (KeyError, TypeError, ValueError) as e:
            self._json({"error": str(e)}, 400)

    def log_message(self, fmt, *args):
        if "/api/" in self.path:
            print(f"{self.command} {self.path} -> {args[1]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve the prototype UI.")
    parser.add_argument("--start-month", type=int, default=SEEDED_MONTHS + 1, choices=range(2, 13),
                        help="first month to upload; earlier months start out reviewed (default 7)")
    SEEDED_MONTHS = parser.parse_args().start_month - 1
    print(f"Open http://{HOST}:{PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
