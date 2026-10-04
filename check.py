"""Step 5: the project's check. Recompute everything from the downloaded files in plain Python (csv, gzip, math, loops: no pandas, numpy, scipy) and require it to agree
with what analyze.R wrote to results/. Python shares no code with analyze.R.

    python3 check.py            (about 5 minutes, ~2.5 GB of memory)

What is recomputed from the raw files, with different code: the audit counts, the monthly totals, every forecast origin (place, month) with its lags, 12-month mean,
size band, new flag and status (filed / gap / closed), the two hand-coded benchmarks (naive, same-month-last-year), and every table in results/ (WAPE, MAE, median APE by year,
month, period, size band, new/established; the survivorship counts and error tables).
What cannot be hand-written: the random forest. Both fitted models (linear model and forest) are taken from data/predictions.csv.gz, which analyze.R wrote, and scored here.
Properties checked instead of the fits: (1) the linear model's forecasts equal exp(coefficients x features) - 1 where the features are rebuilt here from the raw files,
(2) the 20 counties named in the linear model are the 20 with the most places, (3) forest forecasts are finite and non-negative, one forecast per origin, nothing in
the test set is dated before its training window ended.
"""
import csv
import glob
import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
R = HERE / "results"
n_ok = 0


def close(label, got, want, tol=1e-9):
    global n_ok
    n_ok += 1
    got, want = float(got), float(want)
    assert abs(got - want) <= tol * max(1.0, abs(want)), f"{label}: recount {got} != R {want}"


def mi_of(s):                       # "2013-03-31T..." -> year*12 + month - 1
    return int(s[0:4]) * 12 + int(s[5:7]) - 1


def ym_of(t):
    return f"{t // 12}-{t % 12 + 1:02d}"


LAST = mi_of("2026-08")
MODELS = ["naive", "seasonal", "linear", "forest", "linear_nc", "forest_nc"]
BANDS = ["<$5k", "$5-15k", "$15-40k", "$40-100k", "$100k+"]
EDGES = [5000, 15000, 40000, 100000]


def band_of(x):
    for i, e in enumerate(EDGES):
        if x < e:
            return BANDS[i]
    return BANDS[4]


def period_of(t):
    return "pre" if t < mi_of("2020-03") else ("covid" if t <= mi_of("2021-12") else "after")


# ---------- raw files -> series[id][month] = (liq, tot, beg, county)
series = defaultdict(dict)
county_ids = defaultdict(set)
n_raw = n_exact = n_conflict = n_partial = 0
for f in sorted(glob.glob(str(HERE / "data" / "part_*.csv"))):
    with open(f, newline="") as fh:
        rd = csv.reader(fh)
        head = next(rd)
        ix = {h: i for i, h in enumerate(head)}
        for r in rd:
            n_raw += 1
            pid = r[ix["taxpayer_number"]] + "-" + r[ix["location_number"]]
            mi = mi_of(r[ix["obligation_end_date_yyyymmdd"]])
            rec = (int(r[ix["liquor_receipts"]]), int(r[ix["total_receipts"]]), mi_of(r[ix["responsibility_begin_date_yyyymmdd"]]), int(r[ix["location_county"]]))
            s = series[pid]
            old = s.get(mi)
            if old is None:
                s[mi] = rec
            elif old == rec:
                n_exact += 1
            else:
                n_conflict += 1
                if rec[1] > old[1]:
                    s[mi] = rec
            county_ids[int(r[ix["location_county"]])].add(pid)
pull = json.load(open(R / "pull.json"))
assert n_raw == pull["rows"], (n_raw, pull["rows"])

by_month = defaultdict(lambda: [0, 0, 0])      # rows, rows with liquor, liquor dollars
rows_used = zero = neg = gaps = 0
never = late_last = 0
counties = set()
places = 0
for pid, s in series.items():
    for mi in list(s):
        if mi > LAST:
            if mi == mi_of("2026-09"):
                n_partial += 1
            del s[mi]
    if not s:
        continue
    places += 1
    ms = sorted(s)
    total = 0
    for a, b in zip(ms, ms[1:]):
        if b - a > 1:
            gaps += 1
    for mi in ms:
        liq = s[mi][0]
        rows_used += 1
        zero += liq == 0
        neg += liq < 0
        total += liq
        bm = by_month[mi]
        bm[0] += 1
        bm[1] += liq > 0
        bm[2] += liq
        counties.add(s[mi][3])
    never += total == 0
    late_last += ms[-1] < mi_of("2026-07")

audit = {r["item"]: float(r["value"]) for r in csv.DictReader(open(R / "audit.csv"))}
for k, v in [("rows_downloaded", n_raw), ("exact_duplicate_rows_removed", n_exact), ("conflicting_duplicate_rows_removed", n_conflict), ("rows_used", rows_used),
             ("places", places), ("counties", len(counties)), ("first_month", min(by_month)), ("last_month_used", LAST), ("rows_in_partial_last_month_dropped", n_partial),
             ("rows_with_zero_liquor", zero), ("places_never_any_liquor", never), ("negative_liquor_rows", neg), ("gaps_in_a_place_series", gaps),
             ("places_with_last_filing_before_2026_07", late_last)]:
    close("audit " + k, v, audit[k], 0)
mc = list(csv.DictReader(open(R / "monthly_context.csv")))
assert len(mc) == len(by_month)
for r in mc:
    v = by_month[int(r["mi"])]
    close("context places " + r["mi"], v[0], r["places_filing"], 0)
    close("context liq places " + r["mi"], v[1], r["places_with_liquor"], 0)
    close("context total " + r["mi"], v[2], r["liquor_total"], 0)

# ---------- top 20 counties by number of places
cnt = sorted(((len(v), c) for c, v in county_ids.items()), reverse=True)
assert cnt[19][0] > cnt[20][0], "tie at the 20th county"
top20 = {c for _, c in cnt[:20]}

# ---------- forecast origins, recomputed for every row of data/predictions.csv.gz
coef = defaultdict(dict)
for r in csv.DictReader(open(R / "lm_coefs.csv")):
    coef[(r["model"], int(r["year"]))][r["term"]] = float(r["estimate"])
for (m_, y), d in coef.items():
    named = {int(t[len("county_g"):]) for t in d if t.startswith("county_g") and t != "county_gother"}
    assert len(named) == 19 and named <= top20 and "county_gother" in d, "county factor differs from the 20 biggest counties"

# accumulators: finest key (year, period, band, newp, model) -> [n, sum|e|, sum y, [ape...]]
acc = defaultdict(lambda: [0, 0.0, 0.0, []])
accm = defaultdict(lambda: [0, 0.0, 0.0])           # ym, model
surv_year = defaultdict(lambda: [0, 0, 0, 0])
surv_band = defaultdict(lambda: [0, 0, 0, 0])
se = defaultdict(lambda: defaultdict(float))        # (year or None, model) -> sums
so = defaultdict(lambda: defaultdict(float))        # (year, model) -> sums for the "still open today" restriction
n_rows = 0
seen = set()
max_dev = 0.0
last_by_id = {pid: max(s) for pid, s in series.items() if s}
with gzip.open(HERE / "data" / "predictions.csv.gz", "rt", newline="") as fh:
    rd = csv.DictReader(fh)
    for r in rd:
        n_rows += 1
        pid, ym = r["id"], r["ym"]
        t = mi_of(ym + "-01")
        o = t - 1
        s = series[pid]
        assert (pid, t) not in seen
        seen.add((pid, t))
        lag1 = s[o][0]
        assert lag1 > 0 and mi_of("2013-12") <= o <= mi_of("2025-11") and 2019 <= t // 12 <= 2025
        lag2 = s[o - 1][0] if (o - 1) in s else None
        lag12 = s[o - 11][0] if (o - 11) in s else None
        tot = cntm = 0
        for k in range(12):
            if (o - k) in s:
                tot += s[o - k][0]
                cntm += 1
        mean12 = tot / cntm
        beg = s[o][2]
        age = max(t - beg, 0)
        newp = 1 if age < 12 else 0
        y = s[t][0] if t in s else None
        status = "filed" if y is not None else ("gap" if last_by_id[pid] > t else "closed")
        y12 = s[t + 12][0] if (t + 12) in s else None
        band = band_of(mean12)
        naive = float(lag1)
        seasonal = float(lag12 if lag12 is not None else lag1)
        # facts written by R that are not model output must match
        open_now = last_by_id[pid] >= mi_of("2026-07")
        assert r["open_now"] == ("TRUE" if open_now else "FALSE")
        assert r["status"] == status and r["band"] == band and int(r["newp"]) == newp and int(r["lag1"]) == lag1, (pid, ym)
        assert (r["lag12"] == "") == (lag12 is None) and (lag12 is None or int(r["lag12"]) == lag12)
        assert (r["y"] == "") == (y is None) and (y is None or int(r["y"]) == y)
        assert (r["y_plus12"] == "") == (y12 is None) and (y12 is None or int(r["y_plus12"]) == y12)
        assert abs(naive - float(r["naive"])) < 1e-9 and abs(seasonal - float(r["seasonal"])) < 1e-9
        lin, forest, lin_nc, forest_nc = float(r["linear"]), float(r["forest"]), float(r["linear_nc"]), float(r["forest_nc"])
        for v in (lin, forest, lin_nc, forest_nc):
            assert math.isfinite(v) and v >= 0
        if t // 12 <= 2020:                       # no COVID month in those training windows: the _nc models are the same fits
            assert lin_nc == lin and forest_nc == forest
        # (1) the linear forecasts from the coefficients and rebuilt features
        mon = t % 12 + 1
        cty = s[o][3]
        for mname, lval in (("linear", lin), ("linear_nc", lin_nc)):
            c = coef[(mname, t // 12)]
            x = (c["(Intercept)"] + c["l1"] * math.log1p(lag1) + c["l2"] * math.log1p(lag2 if lag2 is not None else lag1)
                 + c["l12"] * math.log1p(lag12 if lag12 is not None else lag1) + c["r12"] * math.log1p(mean12)
                 + (c["has2TRUE"] if lag2 is not None else 0) + (c["has12TRUE"] if lag12 is not None else 0) + c["newp"] * newp + c["lage"] * math.log1p(age))
            if mon > 1:
                x += c[f"mon{mon}"]
            if cty in top20:
                x += c.get(f"county_g{cty}", 0.0)           # the biggest county is the reference level (no coefficient)
            else:
                x += c["county_gother"]
            want = max(math.expm1(x), 0.0)
            max_dev = max(max_dev, abs(want - lval) / max(1.0, want))
            assert abs(want - lval) <= 1e-7 * max(1.0, want), (mname, pid, ym, want, lval)
        # scoring
        yr, per = t // 12, period_of(t)
        preds = {"naive": naive, "seasonal": seasonal, "linear": lin, "forest": forest, "linear_nc": lin_nc, "forest_nc": forest_nc}
        sy = surv_year[yr]
        sy[0] += 1
        sy[1] += status == "filed"
        sy[2] += status == "gap"
        sy[3] += status == "closed"
        if per != "covid":
            sb = surv_band[band]
            sb[0] += 1
            sb[1] += status == "filed"
            sb[2] += status == "gap"
            sb[3] += status == "closed"
        for m in MODELS:
            p = preds[m]
            if status == "filed":
                e = abs(p - y)
                d = so[(yr, m)]
                d["n"] += 1
                d["e"] += e
                d["y"] += y
                if open_now:
                    d["n_o"] += 1
                    d["e_o"] += e
                    d["y_o"] += y
                a = acc[(yr, per, band, newp, m)]
                a[0] += 1
                a[1] += e
                a[2] += y
                if y > 0:
                    a[3].append(e / y)
                b = accm[(ym, m)]
                b[0] += 1
                b[1] += e
                b[2] += y
            if yr <= 2024:
                for key in ((yr, m), (None, m)):
                    d = se[key]
                    if status == "filed":
                        d["e_f"] += abs(p - y)
                        d["y_f"] += y
                        d["e_z"] += abs(p - y)
                        d["y_z"] += y
                        if y12 is not None:
                            d["e_12"] += abs(p - y)
                            d["y_12"] += y
                    elif status == "closed":
                        d["e_z"] += p                     # a closed place sells 0 next month
# one forecast per origin: count origins independently of the file
n_orig = 0
for pid, s in series.items():
    for o, rec in s.items():
        if rec[0] > 0 and mi_of("2018-12") <= o <= mi_of("2025-11"):
            n_orig += 1
assert n_orig == n_rows, (n_orig, n_rows)
close("predictions rows", n_rows, n_orig, 0)


def median(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def merged(keyfn):
    out = defaultdict(lambda: [0, 0.0, 0.0, []])
    for k, a in acc.items():
        g = out[keyfn(k)]
        g[0] += a[0]
        g[1] += a[1]
        g[2] += a[2]
        g[3].extend(a[3])
    return out


def compare(fname, dims, keyfn, groups, with_mdape=True):
    rows = list(csv.DictReader(open(R / fname)))
    assert len(rows) == len(groups), (fname, len(rows), len(groups))
    for r in rows:
        key = keyfn(r)
        n, se_, sy_, apes = groups[key]
        close(f"{fname} n {key}", n, r["n"], 0)
        close(f"{fname} wape {key}", se_ / sy_, r["wape"])
        if "mae" in r:
            close(f"{fname} mae {key}", se_ / n, r["mae"])
        if with_mdape and "mdape" in r:
            close(f"{fname} mdape {key}", median(apes), r["mdape"])


# index of keys inside acc: (year, period, band, newp, model)
compare("scores_year.csv", None, lambda r: (int(r["year"]), r["model"]), merged(lambda k: (k[0], k[4])))
compare("scores_period.csv", None, lambda r: (r["period"], r["model"]), merged(lambda k: (k[1], k[4])))
compare("scores_band.csv", None, lambda r: (r["period"], r["band"], r["model"]), merged(lambda k: (k[1], k[2], k[4])))
compare("scores_new.csv", None, lambda r: (r["period"], int(r["newp"]), r["model"]), merged(lambda k: (k[1], k[3], k[4])))
rows = list(csv.DictReader(open(R / "scores_month.csv")))
assert len(rows) == len(accm)
for r in rows:
    n, e, yy = accm[(r["ym"], r["model"])]
    close("month n", n, r["n"], 0)
    close("month wape " + r["ym"] + r["model"], e / yy, r["wape"])

for fname, groups, kf in [("surv_year.csv", surv_year, lambda r: int(r["year"])), ("surv_band.csv", surv_band, lambda r: r["band"])]:
    rows = list(csv.DictReader(open(R / fname)))
    assert len(rows) == len(groups)
    for r in rows:
        g = groups[kf(r)]
        for name, v in zip(["origins", "filed", "gap", "closed"], g):
            close(f"{fname} {name}", v, r[name], 0)

rows = list(csv.DictReader(open(R / "surv_error.csv")))
assert len(rows) == len(se)
for r in rows:
    d = se[(int(r["year"]) if r["year"] not in ("", "NA") else None, r["model"])]
    close("surv wape_filed", d["e_f"] / d["y_f"], r["wape_filed"])
    close("surv wape_closed_as_zero", d["e_z"] / d["y_z"], r["wape_closed_as_zero"])
    close("surv wape_filed_and_12m_later", d["e_12"] / d["y_12"], r["wape_filed_and_12m_later"])

rows = list(csv.DictReader(open(R / "surv_open.csv")))
assert len(rows) == len(so)
for r in rows:
    d = so[(int(r["year"]), r["model"])]
    close("open n_all", d["n"], r["n_all"], 0)
    close("open n_open", d["n_o"], r["n_open"], 0)
    close("open wape_all", d["e"] / d["y"], r["wape_all"])
    close("open wape_open", d["e_o"] / d["y_o"], r["wape_open"])

imp = list(csv.DictReader(open(R / "rf_importance.csv")))
assert len(imp) == 2 * 7 * 10 and all(float(r["importance"]) >= 0 for r in imp)
print(f"check.py: {n_ok} recomputed numbers agree with results/ (largest linear-forecast deviation {max_dev:.2e}; forecasts checked: {n_rows})")
