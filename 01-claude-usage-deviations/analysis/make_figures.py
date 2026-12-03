"""Figures for the paper, drawn from out/*.json (run aei_analysis.py first).

Run from the study folder:  python analysis/make_figures.py
"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

OUT = pathlib.Path("out")
FIG = pathlib.Path("figures")
FIG.mkdir(exist_ok=True)

BLUE, RED = "#2a78d6", "#e34948"          # diverging pair: above / below expectation
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 8.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.dpi": 220, "savefig.bbox": "tight", "figure.facecolor": "white",
})

SHORT = {
    "Arts, Design, Entertainment, Sports, and Media": "Arts, design, media",
    "Computer and Mathematical": "Computer and mathematical",
    "Life, Physical, and Social Science": "Life, physical, social science",
    "Educational Instruction and Library": "Education and library",
    "Community and Social Service": "Community and social service",
    "Architecture and Engineering": "Architecture and engineering",
    "Sales and Related": "Sales",
    "Legal": "Legal",
    "Business and Financial Operations": "Business and financial",
    "Management": "Management",
    "Healthcare Practitioners and Technical": "Healthcare practitioners",
    "Personal Care and Service": "Personal care and service",
    "Office and Administrative Support": "Office and administrative",
    "Installation, Maintenance, and Repair": "Installation and repair",
    "Production": "Production",
    "Protective Service": "Protective service",
    "Farming, Fishing, and Forestry": "Farming, fishing, forestry",
    "Healthcare Support": "Healthcare support",
    "Food Preparation and Serving Related": "Food preparation and serving",
    "Building and Grounds Cleaning and Maintenance": "Building and grounds cleaning",
    "Transportation and Material Moving": "Transportation",
    "Construction and Extraction": "Construction and extraction",
}


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))["rows"]


groups, countries = load("occ_groups.json"), load("countries.json")
summary = {r["id"]: r for r in load("summary.json")}


def ratio_label(v):
    return f"×{v:.2f}" if v < 0.095 else f"×{v:.1f}"


def log_ratio_axis(ax, axis="y"):
    ticks = [0.03, 0.1, 0.3, 1, 3, 10]
    loc = FixedLocator(ticks)
    fmt = FuncFormatter(lambda v, _: ratio_label(v))
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(loc)
    target.set_major_formatter(fmt)
    target.set_minor_locator(NullLocator())


def usd_axis(ax):
    ticks = [1e3, 3e3, 1e4, 3e4, 1e5]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v / 1000:.0f}k"))
    ax.xaxis.set_minor_locator(NullLocator())


# ---------------------------------------------------------------- Figure 1
data = sorted(groups, key=lambda r: r["log2_ratio"])
fig, ax = plt.subplots(figsize=(6.5, 5.6))
y = np.arange(len(data))
vals = [r["log2_ratio"] for r in data]
ax.barh(y, vals, height=0.66, color=[BLUE if v >= 0 else RED for v in vals], zorder=2)
ax.axvline(0, color=INK2, linewidth=0.9, zorder=3)
ax.set_yticks(y, [SHORT[r["group"]] for r in data], color=INK)
ax.tick_params(axis="y", length=0)
ax.grid(axis="y", visible=False)
xt = np.arange(-5, 5)
ax.set_xticks(xt, [f"×{2 ** v:g}" if v >= 0 else f"×1/{2 ** -v:g}" for v in xt])
ax.set_xlim(-5.4, 4.0)
for yi, r in zip(y, data):
    ax.text(4.05, yi, ratio_label(r["ratio"]), va="center", ha="left", color=INK2, fontsize=8)
ax.set_xlabel("Share of Claude conversations ÷ share of US employment (log scale)")
fig.savefig(FIG / "fig1_representation.png")
plt.close(fig)

# ---------------------------------------------------------------- Figure 2
fig, ax = plt.subplots(figsize=(6.5, 3.9))
sx = [r["speedup"] for r in groups]
sy = [r["ratio"] for r in groups]
ax.scatter(sx, sy, s=34, color=BLUE, edgecolor="white", linewidth=1.2, zorder=3)
ax.set_yscale("log")
log_ratio_axis(ax, "y")
ax.set_ylim(0.02, 16)
ax.axhline(1, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)), zorder=2)
ax.text(max(sx) + 0.35, 1.08, "proportional to employment", ha="right", va="bottom", color=INK2, fontsize=7.5)
offsets = {"Arts, Design, Entertainment, Sports, and Media": (8, 0, "left"),
           "Computer and Mathematical": (8, -2, "left"),
           "Office and Administrative Support": (4, -13, "right"),
           "Community and Social Service": (8, 0, "left"),
           "Construction and Extraction": (8, 0, "left"),
           "Food Preparation and Serving Related": (-8, 0, "right")}
for r in groups:
    if r["group"] in offsets:
        dx, dy, ha = offsets[r["group"]]
        ax.annotate(SHORT[r["group"]], (r["speedup"], r["ratio"]), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=7.5, color=INK)
ax.set_xlabel("Estimated speed-up of the task (time without AI ÷ time with AI)")
ax.set_ylabel("Representation ratio")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"×{v:g}"))
fig.savefig(FIG / "fig2_speedup_vs_representation.png")
plt.close(fig)

# ---------------------------------------------------------------- Figure 3
fig, ax = plt.subplots(figsize=(6.5, 4.3))
gx = np.array([r["gdp_pc"] for r in countries])
ay = np.array([r["aui"] for r in countries])
above = np.array([r["resid"] >= 0 for r in countries])
ax.scatter(gx[above], ay[above], s=22, color=BLUE, edgecolor="white", linewidth=0.9, zorder=3, label="Above income-based expectation")
ax.scatter(gx[~above], ay[~above], s=22, color=RED, edgecolor="white", linewidth=0.9, zorder=3, label="Below expectation")
order = np.argsort(gx)
ax.plot(gx[order], np.array([r["predicted_aui"] for r in countries])[order], color=INK2, linewidth=1.3,
        linestyle=(0, (5, 3)), zorder=2, label="Fitted: ln AUI = a + b · ln GDP")
ax.set_xscale("log")
ax.set_yscale("log")
usd_axis(ax)
ax.yaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3, 1, 3, 10]))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.yaxis.set_minor_locator(NullLocator())
lab = {"Tunisia": (-6, 6, "right"), "Georgia": (-6, 6, "right"), "Morocco": (6, -6, "left"),
       "Angola": (6, -5, "left"), "Bangladesh": (-6, -5, "right"),
       "Saudi Arabia": (6, -6, "left"), "Qatar": (6, -6, "left"), "Australia": (-6, 6, "right")}
for r in countries:
    if r["country"] in lab:
        dx, dy, ha = lab[r["country"]]
        ax.annotate(r["country"], (r["gdp_pc"], r["aui"]), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=7.5, color=INK)
ax.set_xlabel("GDP per person aged 15–64, 2024 (log scale)")
ax.set_ylabel("Anthropic AI Usage Index, May 2026 (log scale)")
ax.legend(loc="upper left", frameon=False, fontsize=7.5)
fig.savefig(FIG / "fig3_countries.png")
plt.close(fig)

# ---------------------------------------------------------------- Figure 4
fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.9), gridspec_kw={"width_ratios": [1.35, 1]})
sp = [r for r in countries if r["speedup"] is not None]
a.scatter([r["gdp_pc"] for r in sp], [r["speedup"] for r in sp], s=18, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
a.set_xscale("log")
usd_axis(a)
a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"×{v:g}"))
a.set_xlabel("GDP per person aged 15–64 (log)")
a.set_ylabel("Estimated speed-up")
a.set_title("(a) Speed-up by country", loc="left", fontsize=8.5, color=INK)
rows = [("No controls", summary["speed_coef_raw"]), ("Task-mix controls", summary["speed_coef_mix"])]
for i, (name, r) in enumerate(rows):
    yy = 1 - i
    a_color = BLUE if i == 0 else RED
    b.plot([r["ci_low"], r["ci_high"]], [yy, yy], color=a_color, linewidth=2, solid_capstyle="round", zorder=3)
    b.scatter([r["value"]], [yy], s=40, color=a_color, edgecolor="white", linewidth=1.2, zorder=4)
    b.text(-0.165, yy + 0.22, f"{name}: " + f"{r['value']:.3f}".replace("-", "−"), ha="left", va="bottom",
           fontsize=7.5, color=INK)
b.axvline(0, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)))
b.set_ylim(-0.6, 1.75)
b.set_yticks([])
b.grid(axis="y", visible=False)
b.spines["left"].set_visible(False)
b.set_xlim(-0.17, 0.03)
b.set_xlabel("Coefficient on ln GDP, 95% CI")
b.set_title("(b) Income coefficient", loc="left", fontsize=8.5, color=INK)
fig.tight_layout(w_pad=2.2)
fig.savefig(FIG / "fig4_composition.png")
plt.close(fig)

print("figures:", sorted(p.name for p in FIG.glob("*.png")))
