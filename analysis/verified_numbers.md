# Verified numbers — derivation ledger

Purpose: the appendix-J figures in the report are the ones a reviewer will recompute first, and the
ones this project has already got wrong once by moving a value from the configuration it was
computed in to another. This file records, for each of them, the formula, the source file, the
full-precision value, the printed value, and the check that now fails if the two drift apart.

Written 2026-12-17, against `results/clock_icc.csv` and the EEO-ERS tree at commit `f459451`
(`registry: adoptions and implementations only`). Re-derive with
`python3 analysis/check_numbers.py`; the four historical errors are re-injected by
`python3 analysis/check_numbers.py --selftest`.

## The p-value grid (B = 500, α = 0.05)

| Quantity | Formula | Source | Full precision | Printed as |
|---|---|---|---|---|
| `resolution_min` | `1/(B+1)` | ERS-6 field | 1/501 = 0.0019960 | ≈ 0.002 |
| `attainable_max` (strictly < α) | `floor(α(B+1))/(B+1)` | ERS-6 field | 25/501 = 0.0499002 | ≈ 0.0499 |
| rank space | `B+1` | — | 501 ranks | 501 |
| largest rejection count reachable | `floor(α(B+1))` | — | 24 of 501, i.e. 25th smallest p = 0.0499 | ≤ 24 |
| control at `B = 50` | `floor(α(B+1))/(B+1)` | first-pass run | 2/51 = 0.0392157 | 0.039 |

`resolution_min` and `attainable_max` are two different quantities and are never to be written as one
"floor": the first is the smallest p the grid can emit, the second the largest long-run rejection rate
an exactly exchangeable null can produce. The numerator 2 belongs to `B = 50` only. The measured 0.060
sits above the `B = 500` ceiling, which is why it is a property of the pooled-resample null and not a
grid artefact — and why the paper cites PhAIL's corrected caption rather than arguing with it.

## The clock (interval vs item, J = 8)

| Clock | τ | Full precision ρ (mean of 16 cells) | `deff = 1 + (J-1)ρ` | Printed as |
|---|---|---|---|---|
| interval | 30 s | 0.345355 | 3.4175 | — |
| interval | 60 s | 0.284276 | 2.9899 | 0.284 / 2.99 |
| interval | 120 s | 0.306185 | 3.1433 | 0.306 / 3.14 |
| item | 30 s | 0.104030 | 1.7282 | — |
| item | 60 s | 0.198383 | 2.3887 | 0.198 / 2.39 |
| item | 120 s | 0.223345 | 2.5634 | — |

Two rules that follow from the table and are the reason it exists:

1. **τ travels with its number.** 0.306 / 3.14 is the pair for 120 s; 0.284 / 2.99 is the pair for
   60 s. The efficiency experiment runs at 120 s, so the figures quoted beside its curves are the
   120 s pair. Quoting 60 s values beside a 120 s horizon is the error `check_numbers.py` case 1 and 2
   reproduce.
2. **J = 8 is a nominal comparison point, not a measured mean.** On the item clock the cluster size
   averages 8.3 intervals in successful episodes and 5.6 in failed ones; on the interval clock the
   cluster size is an outcome, not an input. Every `deff@J=8` above is therefore "at a nominal
   J = 8", which is what Table 3 and Table 4 print in their headers.

## Two related readings, kept because they are quoted next to the above

| Reading | ρ | `deff@J=8` | Where |
|---|---|---|---|
| raw inter-operation time (PhAIL appendix H) | 0.66–0.71 | 5.6–6.0 | not ours; cited |
| interval-level binary, episodes as clusters | 0.284276 | 2.99 | §4.3 |
| item-level binary, episodes as clusters | 0.198383 | 2.39 | §4.1 |
| item-level binary, cells as clusters | 0.080 | 1.56 | §4.3 |

2.39 against 1.56 is the 1.53 factor inside the same clustering that the text calls the
participant-average vs cluster-average contrast; 2.39 against 2.99 is the item/interval distinction at
a fixed horizon. These are different comparisons and the text keeps them apart.

## What guards this file

- `analysis/check_numbers.py` check 1: every ≥2-decimal number in `paper/draft.md` must appear in a
  `results/*.csv` cell, a group statistic over one or two grouping columns, a stated formula, or
  `analysis/number_allowlist.txt`. The allowlist is empty; it stays empty unless an external value
  enters the text, and then the entry names where it came from.
- check 3: `ρ = X` near `τ = T` must equal the `clock_icc.csv` mean for that clock and τ; `deff = D`
  near `ρ = R` and `J = j` must equal `1 + (j-1)R`.
- check 4: `resolution_min = a/b` and `attainable_max = a/b` must have denominator `B+1` and
  numerators `1` and `floor(α(B+1))`.
- `build.sh` runs the checker with `--strict` before pandoc, so a number that cannot be traced stops
  the build rather than reaching a PDF.