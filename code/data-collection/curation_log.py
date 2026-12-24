"""A small structured logger for the curation funnel.

Each pipeline script calls reset_stage() once near the top, then clog() at
every filter point. The counts accumulate in one file so
build_curation_table.py can render the funnel. The calls change no data and no
output.

reset_stage() clears that stage's previous rows, so scripts 1 to 5 can be
re-run in any order and the file always reflects the latest run of each.

Rows are stage, step, n_in, n_out, n_removed, note. Set CURATION_LOG to move
the file.
"""
import os
import csv

LOG = os.environ.get("CURATION_LOG", "curation_counts.csv")
FIELDS = ["stage", "step", "n_in", "n_out", "n_removed", "note"]


def _read():
    if not os.path.exists(LOG):
        return []
    with open(LOG, newline="") as fh:
        return list(csv.DictReader(fh))


def _write(rows):
    with open(LOG, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def reset_stage(stage):
    """Remove any rows from a previous run of this stage (idempotent re-runs)."""
    _write([r for r in _read() if r.get("stage") != stage])


def clog(stage, step, n_out, n_in=None, note=""):
    """Append one funnel row. n_removed is inferred when n_in is supplied."""
    n_out = int(n_out)
    n_removed = "" if n_in is None else int(n_in) - n_out
    rows = _read()
    rows.append({
        "stage": stage,
        "step": step,
        "n_in": "" if n_in is None else int(n_in),
        "n_out": n_out,
        "n_removed": n_removed,
        "note": note,
    })
    _write(rows)
    return n_out
