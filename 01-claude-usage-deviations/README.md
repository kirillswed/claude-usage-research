# 01 · Where Claude use deviates from expectation

A short study of where Claude usage departs from simple baselines: employment for occupations, income for countries. Data: Anthropic Economic Index release of 26 June 2026 (Claude.ai, April and May 2026).

**Paper:** [PDF](paper/claude-usage-deviations.pdf) · [Word](paper/claude-usage-deviations.docx)

## Findings

- **Occupations.** Arts, design and media tasks appear 9.4× more often in US conversations than their share of US employment, and computer and mathematical tasks 6.3×. Construction, transportation and cleaning appear at 0.03–0.06×.
- **Usage vs. estimated benefit.** Groups with larger estimated time savings are not used more (ρ = 0.26, p = 0.24). Thirty of 718 occupations account for half of all conversations.
- **Countries.** Usage per working-age person rises with income with an elasticity of 0.75 (95% CI 0.70–0.81), which replicates Anthropic's 0.7. Country deviations from that line are stable from month to month (r = 0.97).
- **Averages mislead.** Lower-income countries show larger estimated speed-ups, but about 79% of that gap comes from task mix: more coursework and automation, less personal use.

## Reproduce

Requires Python 3.11 or newer.

```bash
cd 01-claude-usage-deviations
pip install -r ../requirements.txt
python scripts/download_data.py      # about 220 MB into data/raw/
python analysis/aei_analysis.py      # writes out/*.json
python analysis/make_figures.py      # writes figures/*.png
```

## Files

| Path | What it is |
|------|------------|
| `analysis/aei_analysis.py` | All statistics: ratios, regressions, bootstrap, robustness checks |
| `analysis/make_figures.py` | The four figures in the paper |
| `scripts/download_data.py` | Fetches the public input files |
| `out/` | Results as JSON (each file also stores the code that produced it) |
| `figures/` | Figures as PNG |
| `paper/` | The paper as PDF and Word |
