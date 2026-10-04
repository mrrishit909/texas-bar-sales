"""Step 6: charts.   python3 charts.py   (pandas, matplotlib) -> charts/00_cover.png, 01_market.png, 02_years.png, 03_months.png, 04_size.png, 05_survivors.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
R = HERE / "results"
INK, DIM, GRID, BG, BLUE, ORANGE, GRAY, GREEN = "#f2f2f0", "#8a8a87", "#1d1d1d", "#0b0b0b", "#3987e5", "#d95926", "#9a9a96", "#3aa876"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                     "axes.edgecolor": "#3a3a3a", "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 13,
                     "axes.titlelocation": "left", "axes.titlepad": 12})
(HERE / "charts").mkdir(exist_ok=True)
CTX = pd.read_csv(R / "monthly_context.csv"); SY = pd.read_csv(R / "scores_year.csv"); SM = pd.read_csv(R / "scores_month.csv"); SP = pd.read_csv(R / "scores_period.csv")
SB = pd.read_csv(R / "scores_band.csv"); SN = pd.read_csv(R / "scores_new.csv"); SV = pd.read_csv(R / "surv_band.csv"); SE = pd.read_csv(R / "surv_error.csv"); SO = pd.read_csv(R / "surv_open.csv")
STY = {"naive": ("Last month", GRAY, "-"), "seasonal": ("Same month last year", DIM, ":"), "linear": ("Linear, COVID in training", BLUE, "--"), "forest": ("Forest, COVID in training", ORANGE, "--"),
       "linear_nc": ("Linear, COVID left out", BLUE, "-"), "forest_nc": ("Forest, COVID left out", ORANGE, "-")}
BANDS = ["<$5k", "$5-15k", "$15-40k", "$40-100k", "$100k+"]
COVID = (2020 + 2 / 12, 2022.0)           # March 2020 to December 2021, as a decimal year


def save(fig, name):
    fig.tight_layout(); fig.savefig(HERE / "charts" / name, dpi=150); plt.close(fig)


def dec(ym):                               # "2020-03" -> decimal year
    return ym.str[:4].astype(int) + (ym.str[5:7].astype(int) - 1) / 12


def per(model, period):
    return float(SP[(SP.model == model) & (SP.period == period)].wape.iloc[0])


def market(axes):                          # drawn to June 2026: the last two months still miss late filers
    c = CTX[CTX.mi <= 2026 * 12 + 5].copy(); c["x"] = 2007 + (c.mi - 2007 * 12) / 12
    a, b = axes
    a.plot(c.x, c.liquor_total / 1e6, color=BLUE, linewidth=1.8); a.axvspan(*COVID, color=ORANGE, alpha=0.13, linewidth=0)
    a.set_title("Liquor receipts, all Texas places"); a.set_ylabel("$ million a month"); a.set_ylim(0, 700); a.set_xlim(2007, 2026.5); a.set_xticks(range(2007, 2027, 3))
    i = c[(c.mi >= 2020 * 12 + 3) & (c.mi <= 2020 * 12 + 4)].liquor_total.idxmin()
    a.annotate(f"April 2020: ${c.loc[i, 'liquor_total'] / 1e6:.0f}M", (c.loc[i, "x"], c.loc[i, "liquor_total"] / 1e6), (2011.2, 70), color=ORANGE, fontsize=9.5, arrowprops={"arrowstyle": "-", "color": ORANGE})
    b.plot(c.x, c.places_filing / 1e3, color=GRAY, linewidth=1.8, label="places filing"); b.plot(c.x, c.places_with_liquor / 1e3, color=GREEN, linewidth=1.8, label="places with liquor receipts")
    b.axvspan(*COVID, color=ORANGE, alpha=0.13, linewidth=0); b.set_title("Places reporting"); b.set_ylabel("thousand a month"); b.set_ylim(0, 26); b.set_xlim(2007, 2026.5); b.set_xticks(range(2007, 2027, 3))
    b.legend(frameon=False, labelcolor=INK, fontsize=9, loc="lower right")


def years(axes):
    a, b = axes
    for m in ["naive", "seasonal", "linear", "forest", "forest_nc"]:
        d = SY[SY.model == m]; lab, col, ls = STY[m]; a.plot(d.year, 100 * d.wape, color=col, linestyle=ls, linewidth=2.2, marker="o", markersize=4, label=lab)
    a.axvspan(2019.6, 2021.4, color=ORANGE, alpha=0.1, linewidth=0)
    a.set_title("Typical error by test year (WAPE)"); a.set_ylabel("% of next month's receipts"); a.set_ylim(0, 70); a.set_xticks(range(2019, 2026)); a.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="upper right")
    n = SY[SY.model == "naive"].set_index("year").wape; w = 0.27
    for k, (m, off) in enumerate([("linear_nc", -w / 2), ("forest_nc", w / 2)]):
        d = SY[SY.model == m].set_index("year").wape; v = 100 * (1 - d / n)
        b.bar(v.index + off, v.values, width=w * 0.92, color=STY[m][1], label=STY[m][0])
    b.axhline(0, color=DIM, linewidth=0.9); b.set_title("Better (+) or worse (-) than last month"); b.set_ylabel("% lower error"); b.set_ylim(-45, 25); b.set_xticks(range(2019, 2026)); b.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="lower right")


def months(ax, notes=True):
    for m in ["naive", "seasonal", "forest", "forest_nc"]:
        d = SM[SM.model == m]; lab, col, ls = STY[m]; ax.plot(dec(d.ym), 100 * d.wape, color=col, linestyle=ls, linewidth=1.9 if m != "seasonal" else 1.5, label=lab)
    ax.axvspan(*COVID, color=ORANGE, alpha=0.1, linewidth=0); ax.set_yscale("log"); ax.set_ylim(8, 1000); ax.set_yticks([10, 20, 50, 100, 300, 1000]); ax.set_yticklabels(["10%", "20%", "50%", "100%", "300%", "1000%"])
    ax.set_title("Typical error by month (WAPE, log scale)"); ax.set_xlim(2019, 2026); ax.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="upper right", ncol=2)
    if not notes:
        return
    d = SM[(SM.model == "naive") & (SM.ym == "2020-04")].wape.iloc[0]; ax.annotate(f"April 2020, last month: {100 * d:.0f}%", (2020 + 3 / 12, 100 * d), (2021.2, 700), color=GRAY, fontsize=9, arrowprops={"arrowstyle": "-", "color": GRAY})
    f = SM[(SM.model == "forest") & (SM.ym == "2023-04")].wape.iloc[0]; ax.annotate(f"April 2023, forest trained through COVID: {100 * f:.0f}%", (2023 + 3 / 12, 100 * f), (2022.0, 140), color=ORANGE, fontsize=9, arrowprops={"arrowstyle": "-", "color": ORANGE})


def size(axes):
    a, b = axes
    ms = ["naive", "seasonal", "linear_nc", "forest_nc"]; w = 0.2; x = np.arange(5)
    for k, m in enumerate(ms):
        v = [100 * SB[(SB.period == "after") & (SB.band == bd) & (SB.model == m)].wape.iloc[0] for bd in BANDS]
        a.bar(x + (k - 1.5) * w, v, width=w * 0.92, color=STY[m][1], alpha=1 if m != "seasonal" else 0.6, label=STY[m][0])
    a.set_xticks(x); a.set_xticklabels(BANDS); a.set_title("By size, 2022 to 2025"); a.set_ylabel("typical error, % of next month"); a.set_xlabel("monthly liquor receipts, mean of the last 12 months")
    a.set_ylim(0, 60); a.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper right")
    x = np.arange(2)
    for k, m in enumerate(ms):
        v = [100 * SN[(SN.period == "after") & (SN.newp == f) & (SN.model == m)].wape.iloc[0] for f in (0, 1)]
        b.bar(x + (k - 1.5) * w, v, width=w * 0.92, color=STY[m][1], alpha=1 if m != "seasonal" else 0.6)
        for xi, vi in zip(x + (k - 1.5) * w, v):
            b.text(xi, vi + 0.6, f"{vi:.0f}", ha="center", fontsize=8.5, color=INK)
    b.set_xticks(x); b.set_xticklabels(["registered 12+ months", "registered under 12 months"]); b.set_title("New or established, 2022 to 2025"); b.set_ylim(0, 40)


def survivors(axes):
    a, b = axes
    x = np.arange(5)
    sh = [100 * SV[SV.band == bd].closed.iloc[0] / SV[SV.band == bd].origins.iloc[0] for bd in BANDS]
    a.bar(x, sh, color=BLUE, width=0.6)
    for xi, v in zip(x, sh):
        a.text(xi, v + 0.008, f"{v:.2f}%", ha="center", fontsize=9, color=INK)
    a.set_xticks(x); a.set_xticklabels(BANDS); a.set_ylim(0, 0.42); a.set_title("Places that never file again after this month"); a.set_ylabel("% of places that filed in the month"); a.set_xlabel("size band")
    labs = ["all that filed", "closers count\nas zero", "kept if filing\n12 months later", "kept if open\ntoday (2026)"]
    w = 0.34; x = np.arange(4)
    for k, m in enumerate(["naive", "forest_nc"]):
        e = SE[(SE.year == 2019) & (SE.model == m)].iloc[0]; o = SO[(SO.year == 2019) & (SO.model == m)].iloc[0]
        v = [100 * e.wape_filed, 100 * e.wape_closed_as_zero, 100 * e.wape_filed_and_12m_later, 100 * o.wape_open]
        b.bar(x + (k - 0.5) * w, v, width=w * 0.92, color=STY[m][1], label=STY[m][0])
        for xi, vi in zip(x + (k - 0.5) * w, v):
            b.text(xi, vi + 0.3, f"{vi:.1f}", ha="center", fontsize=8.5, color=INK)
    b.set_xticks(x); b.set_xticklabels(labs, fontsize=9); b.set_ylim(0, 23); b.set_title("2019 test set, four ways to define it"); b.set_ylabel("typical error (WAPE), %"); b.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="upper right")


def main():
    for name, fn, nax, fs in [("01_market.png", market, 2, (10, 3.9)), ("02_years.png", years, 2, (10, 4.0)), ("03_months.png", months, 1, (10, 3.9)),
                              ("04_size.png", size, 2, (10, 4.1)), ("05_survivors.png", survivors, 2, (10, 4.2))]:
        fig, ax = plt.subplots(1, nax, figsize=fs) if nax > 1 else plt.subplots(figsize=fs)
        fn(ax); save(fig, name)
    n, fo, fn_ = per("naive", "after"), per("forest", "after"), per("forest_nc", "after")
    fig, axes = plt.subplots(1, 2, figsize=(14, 8), gridspec_kw={"width_ratios": [1.25, 1]})
    months(axes[0], notes=False)
    a = axes[1]; ms = ["naive", "seasonal", "linear", "forest", "linear_nc", "forest_nc"]; v = [100 * per(m, "after") for m in ms]
    a.barh(range(6), v, color=[STY[m][1] for m in ms], height=0.62); a.set_yticks(range(6)); a.set_yticklabels([STY[m][0] for m in ms]); a.invert_yaxis(); a.set_xlim(0, 32)
    for i, vi in enumerate(v):
        a.text(vi + 0.4, i, f"{vi:.1f}%", va="center", fontsize=11, color=INK)
    a.set_title("Typical error, 2022 to 2025"); a.set_xlabel("WAPE: % of next month's liquor receipts")
    fig.suptitle(f"Next month's liquor sales: a forest that skips the COVID months beats 'same as last month' by {100 * (1 - fn_ / n):.0f}%;\none that learned from those months, by {100 * (1 - fo / n):.0f}%",
                 x=0.01, ha="left", fontsize=19, color=INK, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(HERE / "charts" / "00_cover.png", dpi=100); plt.close(fig)


if __name__ == "__main__":
    main()
