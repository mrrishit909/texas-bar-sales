# Steps 2-4: audit the table, build one forecasting row per place and month, and score four forecasts of next month's liquor receipts out of sample, in time order.
#
#   R_LIBS_USER=~/Rlib-texas Rscript analyze.R     (R with data.table; ranger for the random forest, see README)
#     -> results/audit.csv monthly_context.csv scores_year.csv scores_month.csv scores_period.csv scores_band.csv scores_new.csv
#        surv_year.csv surv_band.csv surv_error.csv surv_open.csv lm_coefs.csv rf_importance.csv  and  data/predictions.csv.gz (every out-of-sample forecast; not committed)
#
# The unit is an establishment: taxpayer_number + location_number (59,841 of them over 2007-2026). One row of the table = one place, one month, liquor receipts in dollars.
# A forecast ORIGIN is a place-month with liquor receipts above zero; the target is the same place's liquor receipts in the NEXT month. Features use only months up to the origin:
#   lag1 (the origin month), lag2, lag12 (same month a year before the target), the mean of the last 12 months, months since the place's registration began (and a "new" flag, under 12 months),
#   calendar month, and the county (the 20 counties with most places; the rest are "other").
# Forecasts: (1) naive = last month; (2) seasonal naive = the same month last year (last month when the place has no history that long); (3) linear model (lm on log(1+x));
#   (4) random forest (ranger on log(1+x)); plus (5, 6) the same two models trained WITHOUT the COVID months (linear_nc, forest_nc). Models are refit for every test year Y on the 5 years of targets before Y only (<= 300,000 sampled rows), then score all of Y. Never a random split.
# Scores: WAPE = sum |forecast - actual| / sum actual (dollar weighted), MAE in dollars, median absolute percentage error (places with actual > 0).
# Places that stop filing have no actual: scored separately (surv_*.csv), see the survivorship section of the README.
.libPaths(c(path.expand("~/Rlib-texas"), .libPaths()))
suppressPackageStartupMessages({ library(data.table); library(ranger) })
setDTthreads(4); set.seed(20261004)
dir.create("results", showWarnings = FALSE)
out <- function(x, f) fwrite(x, file.path("results", f))

# ---------- Step 2: read and audit
files <- list.files("data", "^part_.*csv$", full.names = TRUE)
raw <- rbindlist(lapply(files, fread, colClasses = list(character = c("taxpayer_number", "location_number"))))
n_raw <- nrow(raw)
mi_of <- function(s) as.integer(substr(s, 1, 4)) * 12L + as.integer(substr(s, 6, 7)) - 1L      # month index: year*12 + month - 1
raw[, `:=`(mi = mi_of(obligation_end_date_yyyymmdd), beg = mi_of(responsibility_begin_date_yyyymmdd), id = paste(taxpayer_number, location_number, sep = "-"))]
dt <- unique(raw[, .(id, mi, beg, county = location_county, liq = liquor_receipts, tot = total_receipts)])
n_dup <- n_raw - nrow(dt)
n_conflict <- nrow(dt) - uniqueN(dt, by = c("id", "mi"))        # same place and month, different amounts (one amended filing): keep the row with the larger total receipts
dt <- dt[order(id, mi, -tot)][!duplicated(dt[order(id, mi, -tot)], by = c("id", "mi"))]
stopifnot(anyDuplicated(dt, by = c("id", "mi")) == 0)
by_month <- dt[, .(rows = .N), by = mi][order(mi)]
LAST <- mi_of("2026-08")                                       # September 2026 holds only the first filings; August is the last month used
rows_partial <- by_month[mi == mi_of("2026-09"), rows]
dt <- dt[mi <= LAST]
setkey(dt, id, mi)
gaps <- dt[, .(g = diff(mi)), by = id][, g]
last_mi <- dt[, .(last = max(mi)), by = id]
audit <- data.table(item = c("rows_downloaded", "exact_duplicate_rows_removed", "conflicting_duplicate_rows_removed", "rows_used", "places", "counties", "first_month", "last_month_used", "rows_in_partial_last_month_dropped",
                             "rows_with_zero_liquor", "places_never_any_liquor", "negative_liquor_rows", "gaps_in_a_place_series", "places_with_last_filing_before_2026_07"),
                    value = c(n_raw, n_dup, n_conflict, nrow(dt), uniqueN(dt$id), uniqueN(dt$county), 2007L * 12L, LAST, rows_partial, sum(dt$liq == 0),
                              dt[, .(s = sum(liq)), by = id][s == 0, .N], sum(dt$liq < 0), sum(gaps > 1), last_mi[last < mi_of("2026-07"), .N]))
out(audit, "audit.csv")
out(dt[, .(places_filing = .N, places_with_liquor = sum(liq > 0), liquor_total = sum(as.numeric(liq))), by = mi][order(mi)], "monthly_context.csv")

# ---------- Step 3: one row per forecast origin
rm(raw); gc(verbose = FALSE)
O <- dt[liq > 0 & mi >= mi_of("2013-12") & mi <= mi_of("2025-11"), .(id, o = mi, county, beg, lag1 = liq)]       # first training window starts Jan 2014; last test target is Dec 2025
at <- function(k) dt[O[, .(id, mi = o + k)], on = .(id, mi), x.liq]       # the place's liquor receipts k months after the origin (NA when not filed)
O[, `:=`(t = o + 1L, y = at(1L), lag2 = at(-1L), lag12 = at(-11L), y_plus12 = at(13L))]
rs <- rep(0, nrow(O)); rn <- rep(0L, nrow(O))
for (k in 0:11) { v <- at(-k); rs <- rs + fifelse(is.na(v), 0, as.numeric(v)); rn <- rn + as.integer(!is.na(v)) }
O[, `:=`(mean12 = rs / rn, n12 = rn)]
O <- merge(O, last_mi, by = "id")
O[, status := fifelse(!is.na(y), "filed", fifelse(last > t, "gap", "closed"))]       # closed = never files again; gap = skips next month, files later
O[, `:=`(has2 = !is.na(lag2), has12 = !is.na(lag12), age = pmax(t - beg, 0L))]
O[, `:=`(newp = as.integer(age < 12L), l1 = log1p(lag1), l2 = log1p(fifelse(has2, lag2, lag1)), l12 = log1p(fifelse(has12, lag12, lag1)), r12 = log1p(mean12), lage = log1p(age))]
top <- dt[, .(n = uniqueN(id)), by = county][order(-n)][1:20, county]
O[, county_g := factor(fifelse(county %in% top, as.character(county), "other"), levels = c(as.character(top), "other"))]
O[, mon := factor(t %% 12L + 1L, levels = 1:12)]
BANDS <- c("<$5k", "$5-15k", "$15-40k", "$40-100k", "$100k+")
O[, band := cut(mean12, c(0, 5000, 15000, 40000, 100000, Inf), labels = BANDS, right = FALSE)]
O[, `:=`(naive = as.numeric(lag1), seasonal = as.numeric(fifelse(has12, lag12, lag1)), year = t %/% 12L, ly = log1p(y))]

# ---------- Step 4: models refit every test year on the 5 years before it, forecasts for the whole year
FORM <- ly ~ l1 + l2 + l12 + r12 + has2 + has12 + newp + lage + mon + county_g
FEATS <- c("l1", "l2", "l12", "r12", "has2", "has12", "newp", "lage", "mon", "county_g")
TEST_YEARS <- 2019:2025
O[, `:=`(linear = NA_real_, forest = NA_real_, linear_nc = NA_real_, forest_nc = NA_real_)]
COVID <- c(mi_of("2020-03"), mi_of("2021-12"))
coefs <- list(); imps <- list(); ntrain <- list()
fit_pair <- function(tr, te, Y, lin, rfc, tag) {            # fit the linear model and the forest on tr, forecast the test rows te, store under columns lin / rfc
  fit <- lm(FORM, data = tr)
  O[te, (lin) := pmax(expm1(predict(fit, newdata = O[te])), 0)]
  cf <- coef(fit); coefs[[paste(Y, tag)]] <<- data.table(model = lin, year = Y, term = names(cf), estimate = unname(cf))
  trf <- as.data.frame(tr[, c("ly", FEATS), with = FALSE]); trf$has2 <- as.integer(trf$has2); trf$has12 <- as.integer(trf$has12)
  rf <- ranger(ly ~ ., data = trf, num.trees = 200, mtry = 5, min.node.size = 20, sample.fraction = 0.7, importance = "impurity", num.threads = 4, seed = Y)
  ted <- as.data.frame(O[te, FEATS, with = FALSE]); ted$has2 <- as.integer(ted$has2); ted$has12 <- as.integer(ted$has12)
  O[te, (rfc) := pmax(expm1(predict(rf, data = ted, num.threads = 4)$predictions), 0)]
  imps[[paste(Y, tag)]] <<- data.table(model = rfc, year = Y, feature = names(rf$variable.importance), importance = unname(rf$variable.importance))
}
for (Y in TEST_YEARS) {
  win <- O[t >= (Y - 5L) * 12L & t <= Y * 12L - 1L & !is.na(y)]
  te <- which(O$year == Y)
  tr <- win[sample.int(.N, min(.N, 300000L))]
  ntrain[[as.character(Y)]] <- nrow(win)
  fit_pair(tr, te, Y, "linear", "forest", "all")
  # same models with the COVID months (targets March 2020 - December 2021) left out of the training window; identical to the above when the window holds none
  if (any(win$t >= COVID[1] & win$t <= COVID[2])) {
    tr2 <- win[t < COVID[1] | t > COVID[2]]; tr2 <- tr2[sample.int(.N, min(.N, 300000L))]
    fit_pair(tr2, te, Y, "linear_nc", "forest_nc", "nc")
  } else {
    O[te, `:=`(linear_nc = linear, forest_nc = forest)]
    coefs[[paste(Y, "nc")]] <- copy(coefs[[paste(Y, "all")]])[, model := "linear_nc"]
    imps[[paste(Y, "nc")]] <- copy(imps[[paste(Y, "all")]])[, model := "forest_nc"]
  }
  gc(verbose = FALSE)
  cat("year", Y, "done", format(Sys.time(), "%H:%M:%S"), "\n")
}
out(rbindlist(coefs), "lm_coefs.csv"); out(rbindlist(imps), "rf_importance.csv")

P <- O[year %in% TEST_YEARS]
P[, ym := sprintf("%d-%02d", t %/% 12L, t %% 12L + 1L)]
P[, period := fifelse(t < mi_of("2020-03"), "pre", fifelse(t <= mi_of("2021-12"), "covid", "after"))]       # COVID window: March 2020 - December 2021
P[, open_now := last >= mi_of("2026-07")]        # the place is still filing in July/August 2026
fwrite(P[, .(id, ym, status, band, newp, lag1, lag12, y, naive, seasonal, linear, forest, linear_nc, forest_nc, y_plus12, open_now)], "data/predictions.csv.gz", compress = "gzip")
cat(sprintf("%s  rows %d\n", "predictions", nrow(P)))

MODELS <- c("naive", "seasonal", "linear", "forest", "linear_nc", "forest_nc")
score <- function(d, by) {          # d: rows with an actual; one score line per group and model
  rbindlist(lapply(MODELS, function(m) {
    d[, { e <- abs(get(m) - y); .(model = m, n = .N, wape = sum(e) / sum(y), mae = mean(e), mdape = median(e[y > 0] / y[y > 0])) }, by = by]
  }))
}
S <- P[status == "filed"]
out(score(S, "year")[order(year, match(model, MODELS))], "scores_year.csv")
out(score(S, "ym")[, .(ym, model, n, wape)][order(ym, match(model, MODELS))], "scores_month.csv")
out(score(S, "period")[order(match(period, c("pre", "covid", "after")), match(model, MODELS))], "scores_period.csv")
out(score(S, c("period", "band"))[order(match(period, c("pre", "covid", "after")), band, match(model, MODELS))], "scores_band.csv")
out(score(S, c("period", "newp"))[order(match(period, c("pre", "covid", "after")), newp, match(model, MODELS))], "scores_new.csv")

# ---------- Survivorship: places that file in month t-1 but not in month t
sv <- function(d, by) d[, .(origins = .N, filed = sum(status == "filed"), gap = sum(status == "gap"), closed = sum(status == "closed")), by = by]
out(sv(P, "year")[order(year)], "surv_year.csv")
out(sv(P[period != "covid"], "band")[order(band)], "surv_band.csv")
# error with closed places counted as zero (their real next-month sales), and error on survivors who also kept filing 12 months later (2019-2024 only: needs t+12 in the data)
se <- function(d, grp) rbindlist(lapply(MODELS, function(m) {
  d[, {
    s <- status == "filed"; z <- status != "gap"            # z: filed or closed; gap places have an unknown (not zero) actual and are left out of both
    keep <- !is.na(y_plus12)
    .(model = m, wape_filed = sum(abs(get(m)[s] - y[s])) / sum(y[s]),
      wape_closed_as_zero = sum(abs(get(m)[z] - fifelse(s[z], as.numeric(y[z]), 0))) / sum(y[z], na.rm = TRUE),
      wape_filed_and_12m_later = if (all(year <= 2024L)) sum(abs(get(m)[s & keep] - y[s & keep])) / sum(y[s & keep]) else NA_real_)
  }, by = grp]
}))
a <- se(P[, c('year', 'status', 'y', 'y_plus12', MODELS), with = FALSE][year <= 2024L], "year")
b <- se(P[, c('year', 'status', 'y', 'y_plus12', MODELS), with = FALSE][year <= 2024L][, grp := "all"], "grp")
setnames(b, "grp", "year"); b[, year := NA_integer_]
out(rbind(a, b)[order(year, match(model, MODELS))], "surv_error.csv")
# the other survivorship trap: keep only the places that are still open today (a "clean" panel). How much of each test year is left, and is the error lower?
out(rbindlist(lapply(MODELS, function(m) S[, .(model = m, n_all = .N, n_open = sum(open_now), wape_all = sum(abs(get(m) - y)) / sum(y),
                                                wape_open = sum(abs(get(m)[open_now] - y[open_now])) / sum(y[open_now])), by = year]))[order(year, match(model, MODELS))], "surv_open.csv")
cat("analysis done\n")
