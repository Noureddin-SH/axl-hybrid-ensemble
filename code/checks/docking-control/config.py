"""Paths, input checksums and output locations for the control-set check.

Each folder under code/checks/ keeps its own copy of this file and they are
deliberately not kept in step. This one points at code/docking/, which no
other does, and at code/data-expansion/, which is where the control set was
drawn from. It does not checksum the locked 3,320-compound master, because
nothing here reads it: 13_control_set.py drew the control set from the
3,797-compound expanded master instead.

What it checks instead. assert_input takes the md5 of the exact file read and
returns it, and the caller writes that digest into its output, so a number
produced here can be traced to the bytes it came from. A row count could not
do that job: this control set has a near-twin on disk, control_set_unique.csv.

Environment overrides:
  REM_CODE_ROOT   the code/ directory, two levels up by default
  REM_QUIET=1     suppress the banner
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_ROOT = os.path.abspath(
    os.environ.get("REM_CODE_ROOT", os.path.join(HERE, "..", "..")))

FROZEN = {
    "docking":        os.path.join(CODE_ROOT, "docking"),
    "data-expansion": os.path.join(CODE_ROOT, "data-expansion"),
}

RESULTS_DIR = os.path.join(HERE, "results")


def results(name):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return os.path.join(RESULTS_DIR, name)


def frozen(folder, *parts):
    if folder not in FROZEN:
        raise KeyError(f"unknown frozen folder {folder!r}; known: "
                       f"{', '.join(sorted(FROZEN))}")
    p = os.path.join(FROZEN[folder], *parts)
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"{p} is absent. Nothing here creates a file in a frozen folder. "
            f"If the layout differs, set REM_CODE_ROOT.")
    return p


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def assert_input(path, expect_md5=None, quiet=False):
    """md5 the file actually read, and record it. If `expect_md5` is given and
    differs, stop: a recompute on a different file is not a recompute."""
    h = md5(path)
    if not quiet:
        print(f"  [rem] input  {os.path.basename(path):<28s} md5 {h}")
    if expect_md5 and h != expect_md5:
        raise AssertionError(
            f"input changed under this script\n  {path}\n  found   : {h}\n"
            f"  expected: {expect_md5}\nThe recorded figures describe the "
            f"expected bytes. Re-derive before quoting anything.")
    return h


def banner():
    print("=" * 78)
    print("  code/remediation/05-docking-control  --  band 0.3, fix-plan item 2")
    print("=" * 78)
    print(f"  [rem] code root   = {CODE_ROOT}")
    for name in sorted(FROZEN):
        mark = "ok " if os.path.isdir(FROZEN[name]) else "MISSING"
        print(f"  [rem] read-only   = {name:<22s} [{mark}]")
    print(f"  [rem] writes to   = {RESULTS_DIR}")


if os.environ.get("REM_QUIET") != "1":
    banner()
