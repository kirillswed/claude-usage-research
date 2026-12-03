"""Deviations in Claude usage: analysis of the Anthropic Economic Index.

Inputs (data/raw/, all from huggingface.co/datasets/Anthropic/EconomicIndex; fetch with scripts/download_data.py):
  aei_claude_ai_2026-06-26.csv       release_2026_06_26, Claude.ai Free/Pro/Max, April and May 2026
  bls_employment_may_2023.csv        release_2025_02_10, US employment by SOC major group (BLS OEWS, May 2023)
  gdp_2024_country.csv               release_2025_09_15, GDP by country, 2024 (IMF)
  working_age_pop_2024_country.csv   release_2025_09_15, population aged 15-64, 2024
Outputs (out/): occ_groups.json, occ_detail.json, countries.json, summary.json, each {rows, meta}.

Run from the study folder:  python analysis/aei_analysis.py   (fixed random seed)
"""
import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path.cwd()
RAW = ROOT / "data" / "raw"
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)
SEED = 20261203
N_BOOT = 5000
MAIN, PREV = "2026-05-01", "2026-04-01"   # main month and the month used for the stability check


def clean(v):
    """JSON has no NaN: write null and round for readability."""
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(v) else round(float(v), 4)
    return v


def write(name, rows, meta_extra=()):
    code = pathlib.Path(__file__).read_text(encoding="utf-8")
    meta = [
        {"label": "aei_analysis.py", "value": code, "type": "code", "lang": "python"},
        {"label": "Input", "value": "aei_claude_ai_2026-06-26.csv; bls_employment_may_2023.csv; "
                                    "gdp_2024_country.csv; working_age_pop_2024_country.csv "
                                    "(huggingface.co/datasets/Anthropic/EconomicIndex)"},
        *meta_extra,
    ]
    rows = [{k: clean(v) for k, v in r.items()} for r in rows]
    (OUT / name).write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False, indent=0),
                            encoding="utf-8")


def spearman(a, b):
    m = pd.notna(a) & pd.notna(b)
    r, p = stats.spearmanr(a[m], b[m])
    return float(r), float(p), int(m.sum())


# ---------------------------------------------------------------- load
aei = pd.read_csv(RAW / "aei_claude_ai_2026-06-26.csv", dtype={"node_external_id": str})


def wide(frame, index):
    """Long format (one metric per row) -> one row per node, metrics as columns."""
    return frame.pivot_table(index=index, columns="metric_id", values="value", aggfunc="first")


# ================================================================ 1. Occupational groups
soc1 = aei[(aei.category_name == "soc_occupation") & (aei.hierarchy_level == 1)
           & aei.geo_id.isin(["GLOBAL", "USA"])]
g = wide(soc1, ["geo_id", "date_start", "node_external_id", "node_name"]).reset_index()

bls = pd.read_csv(RAW / "bls_employment_may_2023.csv")
bls["node_name"] = bls.iloc[:, 0].str.replace(" Occupations", "", regex=False)
bls["emp_share"] = 100 * bls.bls_distribution / bls.bls_distribution.sum()


def group_table(geo, month):
    t = g[(g.geo_id == geo) & (g.date_start == month)].merge(
        bls[["node_name", "emp_share", "bls_distribution"]], on="node_name", how="left", validate="1:1")
    assert t.emp_share.notna().all(), "SOC group without BLS employment"
    t["usage_share"] = 100 * t["pct"] / t["pct"].sum()      # renormalise to classified conversations
    t["ratio"] = t.usage_share / t.emp_share
    t["log2_ratio"] = np.log2(t.ratio)
    t["speedup"] = t.human_only_time_mean * 60 / t.human_with_ai_time_mean
    t["time_saved_pct"] = 100 * (1 - t.human_with_ai_time_mean / (t.human_only_time_mean * 60))
    return t.set_index("node_external_id")


us, us_prev = group_table("USA", MAIN), group_table("USA", PREV)
gl, gl_prev = group_table("GLOBAL", MAIN), group_table("GLOBAL", PREV)

occ_rows = []
for code, r in us.sort_values("log2_ratio", ascending=False).iterrows():
    occ_rows.append({
        "soc": code, "group": r.node_name,
        "employment_share": r.emp_share, "usage_share": r.usage_share,
        "ratio": r.ratio, "log2_ratio": r.log2_ratio,
        "ratio_prev_month": us_prev.loc[code, "ratio"],
        "ratio_global": gl.loc[code, "ratio"],
        "human_only_hours": r.human_only_time_mean, "with_ai_minutes": r.human_with_ai_time_mean,
        "speedup": r.speedup, "time_saved_pct": r.time_saved_pct,
        "work_pct": r.use_case_work_pct, "automation_pct": r.collaboration_bucket_automation_pct,
        "education_years": r.human_education_years_mean,
    })
write("occ_groups.json", occ_rows, [{"label": "Period", "value": "May 2026 (check: April 2026); United States"}])

# ================================================================ 2. Detailed occupations: concentration and usefulness
soc0 = aei[(aei.category_name == "soc_occupation") & (aei.hierarchy_level == 0)
           & (aei.geo_id == "GLOBAL") & (aei.date_start == MAIN)]
d = wide(soc0, ["node_external_id", "node_name"]).reset_index()
d["share"] = 100 * d["pct"] / d["pct"].sum()
d["speedup"] = d.human_only_time_mean * 60 / d.human_with_ai_time_mean
d = d.sort_values("share", ascending=False).reset_index(drop=True)
d["rank"] = np.arange(1, len(d) + 1)
d["cum_share"] = d.share.cumsum()
n_occ = len(d)
top10_share = float(d.share.head(10).sum())
n_for_50 = int((d.cum_share < 50).sum() + 1)
n_for_80 = int((d.cum_share < 80).sum() + 1)
hhi = float(((d.share / 100) ** 2).sum())
group_names = us.node_name.to_dict()
d["soc_group"] = d.node_external_id.str[:2]
detail_rows = [{
    "rank": r["rank"], "soc": r.node_external_id, "occupation": r.node_name,
    "group": group_names.get(r.soc_group), "share": r.share, "cum_share": r.cum_share,
    "speedup": r.speedup, "human_only_hours": r.human_only_time_mean,
    "with_ai_minutes": r.human_with_ai_time_mean,
} for _, r in d.iterrows()]
write("occ_detail.json", detail_rows, [{"label": "Period", "value": "May 2026, all countries"}])

# usefulness vs usage
rho_grp, p_grp, n_grp = spearman(us.speedup, us.log2_ratio)
big = d[d.share >= 0.05]                     # drop occupations with very small samples
rho_det, p_det, n_det = spearman(big.speedup, big.share)

# ================================================================ 3. Countries
cty = aei[(aei.geo_level == "country") & (aei.category_name == "overall")]
c = wide(cty, ["geo_id", "date_start"]).reset_index()
gdp = pd.read_csv(RAW / "gdp_2024_country.csv")
# keep_default_na=False: otherwise Namibia's code "NA" is read as missing
pop = pd.read_csv(RAW / "working_age_pop_2024_country.csv", keep_default_na=False, na_values=[""])
macro = gdp.merge(pop, on="iso_alpha_3", how="inner")
macro["gdp_pc"] = macro.gdp_total / macro.working_age_pop
c = c.merge(macro[["iso_alpha_3", "gdp_pc", "working_age_pop", "country_code", "country_name"]],
            left_on="geo_id", right_on="iso_alpha_3", how="left")
missing_macro = sorted(c[c.gdp_pc.isna()].geo_id.unique())
c = c.dropna(subset=["gdp_pc", "usage_per_capita_index"])
c = c[c.usage_per_capita_index > 0]
c["log_aui"] = np.log(c.usage_per_capita_index)
c["log_gdp"] = np.log(c.gdp_pc)
c["speedup"] = c.human_only_time_mean * 60 / c.human_with_ai_time_mean


def ols(frame):
    res = stats.linregress(frame.log_gdp, frame.log_aui)
    return res.slope, res.intercept, res.rvalue ** 2


cm = c[c.date_start == MAIN].copy()
slope, intercept, r2 = ols(cm)
cm["predicted_aui"] = np.exp(intercept + slope * cm.log_gdp)
cm["resid"] = cm.log_aui - (intercept + slope * cm.log_gdp)
cm["vs_expected"] = np.exp(cm.resid)             # how many times above/below the income-based expectation

rng = np.random.default_rng(SEED)
idx = np.arange(len(cm))
boot = []
for _ in range(N_BOOT):
    s = cm.iloc[rng.choice(idx, size=len(idx), replace=True)]
    boot.append(ols(s)[0])
slope_lo, slope_hi = np.percentile(boot, [2.5, 97.5])

# stability: same model for April, residuals for countries present in both months
cp = c[c.date_start == PREV].copy()
s_prev, i_prev, r2_prev = ols(cp)
cp["resid_prev"] = cp.log_aui - (i_prev + s_prev * cp.log_gdp)
both = cm.merge(cp[["geo_id", "resid_prev"]], on="geo_id")
resid_stability = float(stats.pearsonr(both.resid, both.resid_prev)[0])
# without small countries (population aged 15-64 below 5 million)
s_big, _, r2_big = ols(cm[cm.working_age_pop >= 5e6])
n_big_c = int((cm.working_age_pop >= 5e6).sum())

country_rows = [{
    "iso3": r.geo_id, "iso2": r.country_code, "country": r.country_name,
    "aui": r.usage_per_capita_index, "gdp_pc": r.gdp_pc, "predicted_aui": r.predicted_aui,
    "vs_expected": r.vs_expected, "resid": r.resid,
    "resid_prev_month": (both.set_index("geo_id").resid_prev.get(r.geo_id)),
    "vs_expected_prev": np.exp(both.set_index("geo_id").resid_prev.get(r.geo_id, np.nan)),
    "work_pct": r.use_case_work_pct, "coursework_pct": r.use_case_coursework_pct,
    "personal_pct": r.use_case_personal_pct,
    "automation_pct": r.collaboration_bucket_automation_pct,
    "education_years": r.human_education_years_mean, "speedup": r.speedup,
    "working_age_pop": r.working_age_pop,
} for _, r in cm.sort_values("resid", ascending=False).iterrows()]
write("countries.json", country_rows,
      [{"label": "Model", "value": f"ln(AUI) = {intercept:.3f} + {slope:.3f} * ln(GDP per working-age person), OLS, May 2026"},
       {"label": "No GDP or population data", "value": ", ".join(missing_macro) or "-"}])

# what distinguishes countries that use Claude more than expected
covars = {"work_pct": "Share of work tasks", "coursework_pct": "Share of coursework",
          "automation_pct": "Share of automation", "education_years": "Task complexity (years of education)",
          "speedup": "Estimated speed-up"}
cov_cols = {"work_pct": "use_case_work_pct", "coursework_pct": "use_case_coursework_pct",
            "automation_pct": "collaboration_bucket_automation_pct",
            "education_years": "human_education_years_mean", "speedup": "speedup"}
cov_tests = {k: spearman(cm[cov_cols[k]], cm.resid) for k in covars}
speed_gdp = spearman(cm.speedup, cm.log_gdp)
mix_gdp = {k: spearman(cm[col], cm.log_gdp) for k, col in
           {"coursework": "use_case_coursework_pct", "personal": "use_case_personal_pct",
            "automation": "collaboration_bucket_automation_pct"}.items()}

# Composition effect: ln(speed-up) ~ ln(GDP) without and with task-mix controls
MIX = ["use_case_work_pct", "use_case_coursework_pct",
       "collaboration_bucket_automation_pct", "human_education_years_mean"]


def speed_coef(frame, controls):
    X = np.column_stack([np.ones(len(frame)), frame.log_gdp] + [frame[k] for k in controls])
    beta, *_ = np.linalg.lstsq(X, np.log(frame.speedup), rcond=None)
    return beta[1]


cs = cm.dropna(subset=["speedup"] + MIX)
coef_raw, coef_mix = speed_coef(cs, []), speed_coef(cs, MIX)
rng2 = np.random.default_rng(SEED + 1)
bt = np.array([(speed_coef(s, []), speed_coef(s, MIX)) for s in
               (cs.iloc[rng2.choice(len(cs), size=len(cs), replace=True)] for _ in range(N_BOOT))])
raw_lo, raw_hi = np.percentile(bt[:, 0], [2.5, 97.5])
mix_lo, mix_hi = np.percentile(bt[:, 1], [2.5, 97.5])

# ================================================================ 4. Summary
ratio_stab = float(stats.spearmanr(us.log2_ratio, us_prev.loc[us.index, "log2_ratio"])[0])
us_vs_global = float(stats.spearmanr(us.log2_ratio, gl.loc[us.index, "log2_ratio"])[0])
month_noise = float(np.median(np.abs(us.log2_ratio - us_prev.loc[us.index, "log2_ratio"])))
glob = aei[(aei.geo_id == "GLOBAL") & (aei.category_name == "overall") & (aei.date_start == MAIN)]
glob = glob.set_index("metric_id").value
top_over = us.sort_values("ratio", ascending=False).iloc[0]
top_under = us.sort_values("ratio").iloc[0]

S = [
    ("n_groups", "Occupational groups", len(us), "", None, None, None),
    ("top_over_ratio", f"Most over-represented: {top_over.node_name}", top_over.ratio, "x", None, None, None),
    ("top_under_ratio", f"Most under-represented: {top_under.node_name}", top_under.ratio, "x", None, None, None),
    ("ratio_stability", "Group ranking, April vs May (Spearman)", ratio_stab, "rho", None, None, len(us)),
    ("us_vs_global", "Group ranking, US vs all countries (Spearman)", us_vs_global, "rho", None, None, len(us)),
    ("month_noise_log2", "Median month-to-month change in log2 ratio", month_noise, "log2", None, None, len(us)),
    ("speedup_global", "Estimated task speed-up, all conversations", glob.human_only_time_mean * 60 / glob.human_with_ai_time_mean, "x", None, None, None),
    ("human_only_hours_global", "Mean estimated time without AI", glob.human_only_time_mean, "h", None, None, None),
    ("with_ai_minutes_global", "Mean estimated time with AI", glob.human_with_ai_time_mean, "min", None, None, None),
    ("rho_speed_usage_groups", "Speed-up vs representation, groups (Spearman)", rho_grp, "rho", None, p_grp, n_grp),
    ("rho_speed_usage_detail", "Speed-up vs usage share, occupations >= 0.05% (Spearman)", rho_det, "rho", None, p_det, n_det),
    ("n_occupations", "Occupations with non-zero usage", n_occ, "", None, None, None),
    ("top10_share", "Usage share of the 10 most frequent occupations", top10_share, "%", None, None, None),
    ("n_for_50", "Occupations accounting for 50% of usage", n_for_50, "", None, None, None),
    ("n_for_80", "Occupations accounting for 80% of usage", n_for_80, "", None, None, None),
    ("hhi", "Herfindahl index across occupations", hhi, "", None, None, None),
    ("n_countries", "Countries in the model", len(cm), "", None, None, None),
    ("gdp_elasticity", "Income elasticity of AUI", slope, "", (slope_lo, slope_hi), None, len(cm)),
    ("r2", "Variance explained by income (R2)", r2, "", None, None, len(cm)),
    ("gdp_elasticity_prev", "Income elasticity, April 2026", s_prev, "", None, None, len(cp)),
    ("gdp_elasticity_big", "Income elasticity, countries with >= 5M aged 15-64", s_big, "", None, None, n_big_c),
    ("resid_stability", "Country deviations, April vs May (Pearson)", resid_stability, "r", None, None, len(both)),
    ("rho_speed_gdp", "Speed-up vs country income (Spearman)", speed_gdp[0], "rho", None, speed_gdp[1], speed_gdp[2]),
    ("rho_coursework_gdp", "Coursework share vs income (Spearman)", *mix_gdp["coursework"][:1], "rho", None, mix_gdp["coursework"][1], mix_gdp["coursework"][2]),
    ("rho_personal_gdp", "Personal-use share vs income (Spearman)", *mix_gdp["personal"][:1], "rho", None, mix_gdp["personal"][1], mix_gdp["personal"][2]),
    ("rho_automation_gdp", "Automation share vs income (Spearman)", *mix_gdp["automation"][:1], "rho", None, mix_gdp["automation"][1], mix_gdp["automation"][2]),
    ("speed_coef_raw", "ln(speed-up) on ln(GDP), no controls", coef_raw, "", (raw_lo, raw_hi), None, len(cs)),
    ("speed_coef_mix", "ln(speed-up) on ln(GDP), task-mix controls", coef_mix, "", (mix_lo, mix_hi), None, len(cs)),
    ("speed_coef_explained", "Share of the association explained by task mix", 100 * (1 - coef_mix / coef_raw), "%", None, None, len(cs)),
]
for k, label in covars.items():
    r, p, n = cov_tests[k]
    S.append((f"resid_vs_{k}", f"Country deviation vs {label.lower()} (Spearman)", r, "rho", None, p, n))

ANTHROPIC_SEP2025_ELASTICITY = 0.7   # Anthropic Economic Index report, September 2025 (August 2025 data)
spread_log2 = float(us.log2_ratio.std())
ROBUST = {
    "ratio_stability": lambda v, lo, hi: "Stable" if v >= 0.9 else "Unstable",
    "us_vs_global": lambda v, lo, hi: "Stable" if v >= 0.9 else "Diverges",
    "month_noise_log2": lambda v, lo, hi: (f"Small vs spread across groups ({spread_log2:.2f})"
                                           if v < spread_log2 / 5 else "Comparable to the effect"),
    "gdp_elasticity": lambda v, lo, hi: ("Consistent with Anthropic's 0.7"
                                         if lo <= ANTHROPIC_SEP2025_ELASTICITY <= hi else "Differs from Anthropic's 0.7"),
    "gdp_elasticity_prev": lambda v, lo, hi: "Within the main CI" if slope_lo <= v <= slope_hi else "Outside the main CI",
    "gdp_elasticity_big": lambda v, lo, hi: "Within the main CI" if slope_lo <= v <= slope_hi else "Outside the main CI",
    "resid_stability": lambda v, lo, hi: "Stable" if v >= 0.9 else "Unstable",
    "speed_coef_mix": lambda v, lo, hi: "Not different from zero" if lo <= 0 <= hi else "Association persists",
}
TESTS = ["rho_speed_usage_groups", "rho_speed_usage_detail"] + [f"resid_vs_{k}" for k in covars]

summary_rows = []
for key, label, value, unit, ci, p, n in S:
    lo, hi = (ci if ci else (None, None))
    p_bonf = min(1.0, p * len(covars)) if p is not None and key.startswith("resid_vs_") else None
    if key in ROBUST:
        table, verdict = "robust", ROBUST[key](value, lo, hi)
    elif key in TESTS:
        p_use = p_bonf if p_bonf is not None else p
        table = "tests"
        verdict = ("Significant" if p_use < 0.05 else
                   "Significant only without correction" if p < 0.05 else "No association")
    else:
        table, verdict = None, None
    summary_rows.append({
        "id": key, "label": label, "value": value, "unit": unit, "ci_low": lo, "ci_high": hi,
        "p_value": p, "p_bonferroni": p_bonf, "n": n, "table": table, "verdict": verdict,
    })
write("summary.json", summary_rows,
      [{"label": "Bootstrap", "value": f"{N_BOOT} resamples of countries, seed {SEED}, percentile 95% interval"}])

for r in summary_rows:
    print(f"{r['id']:28s} {r['value']!s:>10}  ci=({r['ci_low']}, {r['ci_high']}) p={r['p_value']} n={r['n']}")
print("missing macro:", missing_macro)
