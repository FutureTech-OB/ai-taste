# Supplementary Tables

This directory contains machine-readable CSV versions of Supplementary Tables ST1-ST24 plus ST2b, the current GPT-5.5 all-field comparison table.
The table files are the released machine-readable table surface used by the
reproduction scripts.

Use:

```bash
python3 scripts/reproduce_tables.py
```

to copy the released table set to `reproduced/tables/` and write checksums.

`TABLE_INDEX.csv` lists each table identifier, filename, and description.

## Audited Reconciliation Notes (December 2026)

- **ST20 junior-panel filtering:** Corrected from raw records (`student_reproducibility.jsonl` and `student_reproducibility_filtered.jsonl`). The unfiltered junior panel comprises **189** raters (individual mean **31.2%**, plurality **43/104 = 41.3%**), yielding **174** retained raters (**31.7%**, plurality **42/103 = 40.8%**) and **15** excluded perfunctory raters (<1 min/pitch, **25.3%**). The earlier `175 / 25.3%` entry erroneously labeled the excluded-group mean as the unfiltered panel mean.
- **Management argmax tie-handling:** For `Qwen3-30B-A3B` on management, record-order tie resolution yields **70/120 (58.3%)**, whereas alphabetical tie resolution yields **69/120 (57.5%)**. The primary single-model versus expert comparison uses `Qwen3-4B`, which has no argmax ties.
- **Matched 89-pitch single-model vs. expert comparison:** On the 89 management pitches with non-tied expert plurality votes, `Qwen3-4B` correctly classifies **55/89 (61.8%)** versus **37/89 (41.6%)** for expert plurality (+20.2 percentage points; two-sided exact McNemar *P* = 0.0096; Bonferroni-adjusted across four SFT models, *P* = 0.0382).
- **RL accuracy denominator:** Counting all 960 attempts (8 invalid outputs scored as incorrect) yields **384/960 (40.0%)**; excluding invalid outputs yields **384/952 (40.3%)** as a sensitivity check.
- **Management ensemble lift:** `73/120 - 71/120 = 2/120 = 1.67` percentage points (rounded to **1.7 pp** rather than subtracting rounded headline percentages).
- **Updated verified figures:** `Figure4`, `Figure5`, `SupplementaryFigure2`, `SupplementaryFigure4` (full 0–1 y-axis retaining all 79 nonempty bins), `SupplementaryFigure5`, and `SupplementaryFigure9` were refreshed to match the audited statistical summaries.
