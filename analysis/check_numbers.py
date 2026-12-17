#!/usr/bin/env python3
"""Check every number in the manuscript against the artifacts that produce it.

The failure this exists to stop is not arithmetic — all four errors caught in review
were arithmetically fine. Each one carried a number out of the configuration where it
was true and set it down in another: a numerator from B = 50 used at B = 500; a
correlation measured at tau = 60 s quoted beside a 120 s curve; a design effect from the
item clock compared with one from the interval clock. A reader cannot see that. A script
can, if it knows which quantity is allowed to appear in which sentence.

Three checks, in increasing severity:

1. **Provenance.** Every decimal with two or more places in `paper/draft.md` must occur
   in `results/*.csv`, or be derivable from those numbers by a documented formula
   (deff = 1 + (J-1)rho, 1/rho, rho as a percentage, sqrt(deff)), or be listed in
   `analysis/number_allowlist.txt` with a reason. A new number typed into prose fails
   here until someone says where it comes from.

2. **Fractions.** `a/b = c` must round to `c`. Catches the arithmetic slips.

3. **Named quantities.** When a sentence says `deff = D` near `rho = R` and `J = j`,
   D must equal 1 + (j-1)R. When it says a correlation `at tau = T` for a named clock,
   the value must match that clock's mean in `results/clock_icc.csv`.

    python3 analysis/check_numbers.py            # report, exit 0
    python3 analysis/check_numbers.py --strict   # exit 1 on any failure

Allowlist format, one entry per line (`#` starts a comment):

    0.66  # PhAIL appendix H, raw-time ICC lower bound, published value
"""
import csv
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_args = [a for a in sys.argv[1:] if not a.startswith("--")]
DRAFT = Path(_args[0]) if _args else ROOT / "paper/draft.md"
RESULTS = ROOT / "results"
ALLOW = ROOT / "analysis/number_allowlist.txt"

# tau values that matter, and the clock names the prose uses for them
CLOCK_WORDS = {
    "interval": ["interval", "inter-operation", "interval-clock"],
    "item": ["item", "item-clock"],
}


def load_csv_numbers():
    """Every numeric cell in results/, rounded to 1-4 places, as strings."""
    seen = {}
    for f in sorted(RESULTS.glob("*.csv")):
        with open(f, newline="", encoding="utf-8") as fh:
            for row in csv.reader(fh):
                for cell in row:
                    try:
                        v = float(cell)
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(v):
                        continue
                    for d in (1, 2, 3, 4):
                        seen.setdefault(f"{round(v, d):.{d}f}", f.name)
    return seen


def load_csv_stats():
    """Means, medians, minima and maxima of every numeric column, overall and within
    every grouping column (tau, clock, benchmark, model, object, ...).

    The paper quotes aggregates — a mean ICC of 0.284 over the 16 cells at tau = 60,
    a range 0.093-0.336, a median 0.207 — and tables.py computes those from these
    columns. They are provenance, and a checker that only looked at raw cells would
    flag every one of them.
    """
    import statistics
    out = {}

    def add(tag, vals):
        vals = [v for v in vals if math.isfinite(v)]
        if not vals:
            return
        for stat, val in (("mean", statistics.fmean(vals)),
                          ("median", statistics.median(vals)),
                          ("min", min(vals)), ("max", max(vals))):
            for d in (1, 2, 3, 4):
                out.setdefault(f"{round(val, d):.{d}f}", f"{tag}:{stat}")

    for f in sorted(RESULTS.glob("*.csv")):
        rows = list(csv.DictReader(open(f, encoding="utf-8")))
        if not rows:
            continue
        numeric, categorical = {}, {}
        for k in rows[0]:
            vals, cats = [], set()
            for r in rows:
                cell = (r.get(k) or "").strip()
                try:
                    vals.append(float(cell))
                except ValueError:
                    if cell:
                        cats.add(cell)
            if vals:
                numeric[k] = [(r.get(k) or "").strip() for r in rows]
            if cats and len(cats) <= 12:
                categorical[k] = cats
            elif vals and len({v for v in vals}) <= 12 and all(float(v).is_integer() for v in vals):
                # tau and J are numbers but they are group keys: the paper quotes
                # object-by-tau means, and those need tau to be a category.
                categorical[k] = {str(int(v)) for v in vals}
        for k in numeric:
            add(f"{f.name}:{k}", [float(v) for v in numeric[k] if _isnum(v)])
        for gk, values in categorical.items():
            for val in values:
                sel = [r for r in rows if (r.get(gk) or "").strip() == val]
                for k in numeric:
                    add(f"{f.name}:{k}[{gk}={val}]",
                        [float(r[k]) for r in sel if r.get(k) and _isnum(r[k])])

        # two-way groups: the paper quotes object-by-tau means (a design rho of 0.443 is
        # the mean rho_hi over four models for one object at one tau), and a one-way
        # index cannot see those.
        keys = sorted(categorical)
        for a_i, ga in enumerate(keys):
            for gb in keys[a_i + 1:]:
                for va in categorical[ga]:
                    for vb in categorical[gb]:
                        sel = [r for r in rows
                               if (r.get(ga) or "").strip() == va and (r.get(gb) or "").strip() == vb]
                        if len(sel) < 2:
                            continue
                        for k in numeric:
                            add(f"{f.name}:{k}[{ga}={va},{gb}={vb}]",
                                [float(r[k]) for r in sel if r.get(k) and _isnum(r[k])])
    return out


def _provenanced(value, dp, prov):
    """True if some artifact number rounds to `value` at `dp` places.

    Compared numerically rather than as strings: the paper's median of 16 cells prints
    as 0.207 because the underlying 0.2065 rounds up under half-up, while Python's
    round() gives 0.206. Both are the same number to within half a unit in the last
    place, and that is the tolerance this uses.
    """
    tol = 0.5 * 10 ** -dp + 1e-9
    lo, hi = 0, len(prov) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if prov[mid] < value - tol:
            lo = mid + 1
        elif prov[mid] > value + tol:
            hi = mid - 1
        else:
            return True
    return False


def _isnum(x):
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


def derived_numbers(base):
    """Values the paper is allowed to compute from the base set, by stated formula."""
    out = {}
    rhos = {}
    for s in base:
        try:
            v = float(s)
        except ValueError:
            continue
        if 0 < v < 1:            # candidate correlation
            rhos[round(v, 4)] = s
    for rho in rhos:
        for J in range(2, 13):
            out.setdefault(f"{round(1 + (J - 1) * rho, 2):.2f}", "deff = 1+(J-1)rho")
            out.setdefault(f"{round(1 + (J - 1) * rho, 3):.3f}", "deff = 1+(J-1)rho")
        if rho > 0:
            out.setdefault(f"{round(1 / rho, 1):.1f}", "1/rho")
            out.setdefault(f"{round(1 / rho, 2):.2f}", "1/rho")
        out.setdefault(f"{round(100 * rho, 1):.1f}", "rho as percent")
        out.setdefault(f"{round(1 - rho, 3):.3f}", "1-p")
        out.setdefault(f"{round(1 - rho, 2):.2f}", "1-p")
        out.setdefault(f"{round(rho * (1 - rho), 3):.3f}", "p(1-p)")
        out.setdefault(f"{round(rho * (1 - rho), 4):.4f}", "p(1-p)")
        out.setdefault(f"{round(math.sqrt(1 + 7 * rho), 1):.1f}", "sqrt(deff@J=8)")
        out.setdefault(f"{round(math.sqrt(1 + 7 * rho), 2):.2f}", "sqrt(deff@J=8)")
    return out


def load_allowlist():
    out = {}
    if not ALLOW.exists():
        return out
    for line in ALLOW.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        value, _, reason = line.partition("#")
        out[value.strip()] = reason.strip() or "(no reason given)"
    return out


DECIMAL = re.compile(r"(?<![\w.])(\d+\.\d{2,})(?![\w.])")
FRACTION = re.compile(r"(?<![\d.])(\d+)\s*/\s*(\d+)(?![\d.])\s*(?:=|≈|\\approx)\s*(\d+\.?\d*)")
DEFF_CLAIM = re.compile(r"deff\}?\s*=\s*(\d+\.\d+)")
RHO_CLAIM = re.compile(r"\\rho\s*=\s*(\d\.\d+)")
J_CLAIM = re.compile(r"(?:nominal\s+)?\$?J\s*=\s*(\d+)")
TAU_CLAIM = re.compile(r"\\tau\s*=\s*(\d+)")
# a point claim in the paper's own form: "\rho = 0.306 at \tau = 120 s"
RESOLUTION_EQ = re.compile(r"resolution\\_min\}?\s*=\s*(\d+)\s*/\s*(\d+)")
ATTAINABLE_EQ = re.compile(r"attainable\\_max\}?\s*=\s*(\d+)\s*/\s*(\d+)")
RHO_AT_TAU = re.compile(r"\\rho\s*=\s*(\d\.\d+)[^.]{0,60}?\\tau\s*=\s*(\d+)")


def clocks_from_csv():
    """Mean rho per clock per tau, from clock_icc.csv, as the paper's Table 3 does."""
    path = RESULTS / "clock_icc.csv"
    if not path.exists():
        return {}
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    out = {}
    for tau in sorted({r["tau"] for r in rows}):
        sel = [r for r in rows if r["tau"] == tau]
        for clock, col in (("interval", "rho_op"), ("item", "rho_item")):
            vals = [float(r[col]) for r in sel if r[col]]
            if vals:
                out[(clock, int(tau))] = sum(vals) / len(vals)
    return out


def main():
    strict = "--strict" in sys.argv
    text = DRAFT.read_text(encoding="utf-8")
    lines = text.split("\n")

    base = load_csv_numbers()
    stats = load_csv_stats()
    derived = derived_numbers(base)
    allow = load_allowlist()
    prov = sorted({float(x) for x in list(base) + list(stats) + list(derived)} |
                  {float(k) for k in allow if _isnum(k)})
    means = clocks_from_csv()

    problems = []
    unknown = []

    # ---- 1. provenance -------------------------------------------------
    try:
        ref_start = lines.index("# References") + 1
    except ValueError:
        ref_start = len(lines)

    for i, line in enumerate(lines, 1):
        if i >= ref_start:
            break
        if line.startswith("```") or line.lstrip().startswith("|"):
            continue          # code and tables are generated from CSVs upstream
        for m in DECIMAL.finditer(line):
            v = m.group(1)
            if v in allow or _provenanced(float(v), len(v.split(".")[1]), prov):
                continue
            unknown.append((i, v, line.strip()[:110]))

    # ---- 2. fractions --------------------------------------------------
    for i, line in enumerate(lines, 1):
        for m in FRACTION.finditer(line):
            a, b, shown = int(m.group(1)), int(m.group(2)), m.group(3)
            if b == 0:
                problems.append((i, f"{a}/{b} has a zero denominator"))
                continue
            truth = a / b
            shown_v = float(shown)
            dp = len(shown.split(".")[1]) if "." in shown else 0
            if abs(round(truth, dp) - shown_v) > 1e-12:
                problems.append((i, f"{a}/{b} = {truth:.6f}, prose says {shown}"))

    # ---- 3. named quantities ------------------------------------------
    for i, line in enumerate(lines, 1):
        d = DEFF_CLAIM.search(line)
        r = RHO_CLAIM.search(line)
        j = J_CLAIM.search(line)
        if d and r and j:
            want = 1 + (int(j.group(1)) - 1) * float(r.group(1))
            if abs(want - float(d.group(1))) > 0.006:
                problems.append((i, f"deff {d.group(1)} != 1+({j.group(1)}-1)*{r.group(1)} = {want:.3f}"))

        for m in RHO_AT_TAU.finditer(line):
            rho, tau = float(m.group(1)), int(m.group(2))
            after = line[m.end():m.end() + 90].lower()
            before = line[max(0, m.start() - 90):m.start()].lower()
            if "–" in before[-6:] or " to " in before[-6:]:
                continue                       # a range endpoint, not a point claim
            clock = None
            for name, words in CLOCK_WORDS.items():
                if any(w in after or w in before for w in words):
                    clock = name
                    break
            if not clock:
                continue
            key = (clock, tau)
            if key in means and abs(means[key] - rho) > 0.005:
                problems.append((i, f"rho {rho} claimed for the {clock} clock at tau={tau}, "
                                    f"clock_icc.csv mean is {means[key]:.4f}"))

    # ---- 4. grid quantities named correctly ---------------------------
    # The error this catches is semantic, not arithmetic: "2/501 = 0.004" is a true
    # division that answers no question anyone asked. Only the explicit named forms are
    # checked — `resolution_min = a/b` and `attainable_max = a/b` — because prose also
    # quotes 2/51 from the B = 50 case, where 2 is a count of grid points that reject
    # and not a bound at all.
    for i, line in enumerate(lines, 1):
        if i >= ref_start:
            break
        bm = re.search(r"B\s*=\s*(\d+)", line)
        if not bm:
            continue
        B = int(bm.group(1))
        alpha = 0.05
        for name, rx in (("resolution", RESOLUTION_EQ), ("attainable", ATTAINABLE_EQ)):
            for m in rx.finditer(line):
                a, b = int(m.group(1)), int(m.group(2))
                if b != B + 1:
                    problems.append((i, f"{name} at B={B} should have denominator {B + 1}, "
                                        f"prose carries {a}/{b}"))
                    continue
                want = 1 if name == "resolution" else math.floor(alpha * (B + 1))
                if a != want:
                    problems.append((i, f"{name} at B={B}, alpha={alpha} is {want}/{B + 1}, "
                                        f"prose carries {a}/{B + 1}"))

    # ---- report --------------------------------------------------------
    if unknown:
        print(f"unprovenanced numbers: {len(unknown)}")
        for i, v, ctx in unknown[:40]:
            print(f"  draft.md:{i}  {v:>8}   {ctx}")
        if len(unknown) > 40:
            print(f"  … {len(unknown) - 40} more")
    if problems:
        print(f"\ncontradictions: {len(problems)}")
        for i, msg in problems:
            print(f"  draft.md:{i}  {msg}")
    if means:
        print("\nclock means used for check 3: " +
              ", ".join(f"{c}@{t}={v:.3f}" for (c, t), v in sorted(means.items())))

    if not unknown and not problems:
        print("all numbers trace to results/, a stated formula, or the allowlist")
        return 0
    return 1 if strict else 0


SELFTEST_CASES = [
    # (snippet, what it reproduces, substring the failure must contain)
    ("The interval binary is $\\rho = 0.306$ at $\\tau = 60$ s on the interval clock.",
     "a 120 s value quoted beside a 60 s horizon", "clock_icc.csv mean is 0.284"),
    ("With $\\rho = 0.284$ and $J = 8$, $\\mathrm{deff} = 3.14$.",
     "a design effect from the other clock", "deff 3.14 !="),
    ("The bound is 0.9182 of the episodes.",
     "a number typed into prose", "0.9182"),
    ("At $B = 500$ with $\\alpha = 0.05$, $\\mathrm{attainable\\_max} = 2/501$.",
     "a numerator carried over from B = 50", "attainable at B=500"),
]


def selftest():
    import subprocess
    import tempfile
    ok = True
    for snippet, what, needle in SELFTEST_CASES:
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as fh:
            fh.write(snippet + "\n")
            path = fh.name
        r = subprocess.run([sys.executable, __file__, path, "--strict"],
                           capture_output=True, text=True)
        caught = r.returncode == 1 and needle in (r.stdout + r.stderr)
        print(f"  {'ok  ' if caught else 'MISS'} {what}")
        if not caught:
            print("       expected:", needle)
            print("       got:", (r.stdout + r.stderr).strip()[:400])
            ok = False
        Path(path).unlink()
    print("selftest:", "all four historical errors are caught" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    sys.exit(main())