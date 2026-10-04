# Can next month's liquor sales at a Texas bar be predicted?

Every month, each Texas place licensed to sell mixed drinks reports its liquor, wine and beer receipts to the Comptroller. Take one place's last months and predict its liquor receipts next month, testing only on months after the ones the model learned from. Five questions:
- how much better than "same as last month" and "same month last year" can a linear model and a random forest do;
- what the COVID break (March 2020 to December 2021) does to every method, and to a model that learned from it;
- whether big and small places, and new and established ones, are equally predictable;
- what happens to the test when a place closes (the survivorship trap);
- how the answers change with the test year, 2019 to 2025.

The question follows DataCamp's "Predict Future Sales of Fast-Food Menu Items" (regression, feature engineering, time-aware validation in R), run on a real, public, bigger table in place of the course file. The page with the results and the charts is the build log:

Build log: https://mrrishit909.github.io/projects/texas-bar-sales/

## Data

Texas Comptroller of Public Accounts, "Mixed Beverage Gross Receipts", on the State of Texas Open Data Portal: https://data.texas.gov/resource/naix-2893 (SODA API; the dataset id in the brief, naz8-j4nc, is a Chicago COVID table). One row per permitted location per month, January 2007 to 2026-08 used (September 2026 held only 749 early filings and is dropped): 3,848,245 rows downloaded on 2026-10-04, 8 of 24 columns chosen server-side with `$select`, 100,000 rows a page ordered by `:id`, with the User-Agent `research-portfolio (Rishit Raj Mathur)`. About 395 MB, fetched by `download.R` (checksums in `results/pull.json`), not committed. Place names, addresses and permit numbers are never downloaded; a place is only its taxpayer and location numbers, and nothing at that level is committed: `results/` holds counts, size bands and totals.

Licence: the dataset page carries no licence field, only the attribution "Texas Comptroller of Public Accounts" and the description "This file contains a list of taxpayers required to report mixed beverage gross receipts tax reports under Tax Code Chapter 183, Subchapter B. The list provides taxpayer names, amounts reported, and other public information." The Comptroller's privacy page says "All information collected or maintained by CPA is subject to public disclosure unless specifically excepted from disclosure by the Texas Public Information Act (PIA)". `data.texas.gov/robots.txt` asks for a 1 second crawl delay, which the downloader respects. No open licence is stated, so only aggregates are published here. Cite: Texas Comptroller of Public Accounts, Mixed Beverage Gross Receipts, data.texas.gov/resource/naix-2893, retrieved 2026-10-04.

```
R_LIBS_USER=~/Rlib-texas Rscript download.R     # data/part_*.csv, results/pull.json  (R with curl, jsonlite, digest)
R_LIBS_USER=~/Rlib-texas Rscript analyze.R      # results/*, data/predictions.csv.gz  (R with data.table, ranger; about 10 minutes, ~3.5 GB)
python3 check.py                                # plain Python, no packages; about 5 minutes
python3 charts.py                               # pandas, matplotlib
```

`ranger` (the random forest) was built from source with one line changed (`lgamma_r` to `std::lgamma`, which the macOS toolchain lacks) into `~/Rlib-texas`. That changes nothing in the forest.

## Steps

1. **Download** the table by SODA API, paged and checksummed.
2. **Audit.** 21 exact duplicate rows and 1 pair of conflicting rows (one amended filing: the row with the larger total receipts is kept); the partial last month; the 3,223 gaps (a place skips a month and files again) in 59,833 places' series; 532,533 rows (13.8%) with zero liquor receipts, and 7,418 places that never report any liquor (beer and wine only). 37,022 of the 59,833 places (62%) had stopped filing before July 2026.
3. **Forecast origins.** An origin is a place-month with liquor receipts above zero; the target is the same place's liquor receipts next month. Features use only months up to the origin: last month, two months back, the same month a year before the target, the mean of the last 12 months, months since registration began (and a flag for under 12), calendar month, and county (the 20 counties with most places over all years, the rest "other"; a mild look-ahead in how the feature is defined). The models take the continuous 12-month mean as the size feature; the size band is used only to report errors. A place that does not file next month has no target and is kept aside (step 6).
4. **Models.** For each test year 2019 to 2025 the linear model (`lm` on log of 1 + receipts) and the random forest (`ranger`, 200 trees, on the same scale) are refitted on the five years of targets before that year only (at most 300,000 sampled rows), then score every month of the test year. A second pair, "COVID left out", drops targets from March 2020 to December 2021 from the training window. Two benchmarks, coded by hand: last month, and the same month last year (last month when the place has no history that long).
5. **Scores.** Typical error is WAPE, the sum of absolute errors over the sum of actual receipts (dollar weighted, so big places count more), with the mean absolute error in dollars and the median absolute percentage error in `results/`. By test year, month, period (before COVID: January 2019 to February 2020; COVID: March 2020 to December 2021; after: 2022 to 2025), size band (mean of the last 12 months) and new or established.
6. **Survivorship.** Places that file in month t-1 but not in month t: how many never file again and how many skip a month; how much error changes if they are counted as zero, if the test keeps only places that file 12 months later, or only those still filing in 2026.
7. **Check.** `check.py` recomputes the audit, every origin with its lags and status, the two benchmarks and every score in plain Python (csv, gzip, math and loops: no pandas, numpy or scipy), 2,817 numbers to a relative tolerance of 1e-9, from the raw files. The two library-fitted models cannot be hand-written: their out-of-sample forecasts are read from `data/predictions.csv.gz` (1,355,667 forecasts, not committed) and scored by `check.py`; the linear forecasts are also rebuilt from the coefficients in `results/lm_coefs.csv` and the recomputed features (largest difference 1.5e-14); the forest is not independently refitted.
8. **Charts.**

## Results

All numbers are computed in R (`analyze.R`) and recomputed by `check.py`.

- **The market.** 59,833 places, 235 counties, 3,847,474 place-months. Liquor receipts were $357M in February 2020 and $30M in April; the number of places with liquor receipts fell from 15,269 to 6,812. 2025 totalled $6.2B against $4.2B in 2019 (not adjusted for inflation or for the places added).
- **Before COVID the models win clearly.** 210,483 forecasts, January 2019 to February 2020. Typical error: last month 19.4%, same month last year 21.4%, linear 17.8%, forest 16.4%, which is 16% below last month's.
- **In the COVID window nothing beats "last month".** 301,896 forecasts, March 2020 to December 2021: last month 27.9%, linear 31.8% to 35.9% depending on whether COVID was left out of training, forest 34.4% to 36.6%, same month last year 61.0% (a year earlier was a different world). In April 2020 last month's error was 571%: total liquor receipts fell from $196M in March to $30M, so "last month" was wrong by several times the actual amount.
- **A model that learned from COVID still pays for it in 2025.** Trained on 2020 to 2024, the linear model reads the 2020 shutdown as a seasonal pattern: its April coefficient is -0.82 (on the log scale; +0.17 when COVID is left out) and its April 2025 error is 64% against 23% for last month. Over 2022 to 2025 (840,069 forecasts): last month 20.7%, same month last year 26.2%, linear with COVID in training 25.8%, forest with COVID in training 20.5% (0.7% below last month), linear with COVID left out 19.3%, forest with COVID left out 18.3% (12% below last month).
- **The year makes a difference.** Forest with COVID left out against last month, by test year: 2019 16.1% against 19.1%; 2020 40.6% against 39.6%; 2021 28.6% against 20.6%; 2022 19.5% against 19.9%; 2023 17.0% against 19.2%; 2024 18.6% against 21.9%; 2025 18.0% against 21.7%. In 2020 and 2021 the models are the same as or worse than last month.
- **Size.** For 2022 to 2025 the forest (COVID left out) against last month, by monthly liquor receipts: <$5k 39% against 37%; $5-15k 23% against 23%; $15-40k 17% against 19%; $40-100k 16% against 18%; $100k+ 19% against 22%. The models help mid-sized and large places and do nothing for the smallest ones.
- **New places.** Places registered under 12 months: forest 28.3% and linear 28.4% against 27.0% for last month (84,245 forecasts); established places: forest 17.5% against 20.2%. On a place with under a year of history the models do no better than last month.
- **The closing trap is small month to month.** Of 1,355,667 forecasts made for the next month, 2,817 (0.21%) were for places that never filed again and 402 (0.03%) for places that skipped a month; outside the COVID window the share that closes is 0.32% of the smallest places' and 0.12% of the largest's. A test set of places that filed leaves them out; counting each as selling zero adds 0.1 points to the last-month error (21.9% to 22.0%, 2019 to 2024) and 0.1 to the forest's.
- **The survivor filter is not neutral.** Keeping only places that also filed 12 months later lowers last month's error by 0.4 points (2019 to 2024). Keeping only the places still filing in 2026, a common way to get a tidy panel, leaves 59% of the 2019 test forecasts and lowers last month's 2019 error from 19.1% to 18.2% and the forest's from 16.1% to 15.1%; the places that left carried the larger errors.
- **What the forest uses.** Its impurity importance in the 2025 fit is led by last month, the 12-month mean and two months back; calendar month and county matter little.

## Not done, and caveats

- The forecast is of what a place reports to the Comptroller. Receipts are self-reported tax filings; a changed owner gets a new taxpayer or location number, so a sale looks like a closing plus a new place, and "closed" here only means "never files again" (3,223 places skipped months and came back).
- Only liquor receipts above zero last month are forecast; places that sell only beer or wine, and a place coming back after a zero month, are not in the population.
- WAPE is dollar weighted and exceeds 100% when actual sales collapse (April 2020); the log-scale chart is for that reason. Forecasts are median-like (the models fit the log scale, no bias correction).
- One random forest (200 trees, mtry 5, no tuning) and one linear model; no gradient-boosted trees, no tuning, no one-year-ahead forecasts, no prediction intervals. The count of weekend days in a month, holidays, weather and prices were not used, so the part of the error that is the calendar is not separated from the rest.
- The five-year training window and the COVID window (March 2020 to December 2021) are choices; the "COVID left out" models are fitted only on targets before the test year, so they never see the future, but dropping the months is a judgement made after seeing what happened.
- The linear model and the forest are not independently refitted by `check.py`; their forecasts are scored from the stored file, and the linear forecasts are rebuilt from the coefficients.
- The brief asked for the out-of-sample forecasts in `results/`; they are in `data/predictions.csv.gz` instead, because each row carries a place's taxpayer and location number (64 MB, not committed). Rerunning `analyze.R` reproduces them (a second full run gave identical result files).
- No place names, addresses or ids are published; `data/` (raw downloads and every forecast, with ids) is not committed.
- Texas only, September 2026 and the late filers of July and August 2026 are incomplete; none of those months is a test month.
