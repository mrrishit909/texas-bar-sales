# Step 1: the raw table this project analyses.
#   Source: Texas Comptroller of Public Accounts, "Mixed Beverage Gross Receipts" (one row per permitted location per month), on the State of Texas
#   Open Data Portal, https://data.texas.gov/resource/naix-2893 (SODA API). Dataset id is naix-2893 (the brief's naz8-j4nc is a Chicago COVID table).
#   Licence: the dataset page carries no licence field, only "Attribution: Texas Comptroller of Public Accounts" and the description "This file contains a list of
#   taxpayers required to report mixed beverage gross receipts tax reports under Tax Code Chapter 183, Subchapter B. The list provides taxpayer names, amounts
#   reported, and other public information." The Comptroller states that "All information collected or maintained by CPA is subject to public disclosure unless
#   specifically excepted ... by the Texas Public Information Act" (comptroller.texas.gov/about/policies/privacy.php). data.texas.gov/robots.txt allows the API
#   (Crawl-delay 1). Taxpayer names, location names and addresses are never selected here, and nothing raw is committed: only aggregates in results/.
#   Citation: Texas Comptroller of Public Accounts, Mixed Beverage Gross Receipts, data.texas.gov/resource/naix-2893, retrieved <pulled date in results/pull.json>.
#   Rscript download.R   -> data/part_NNN.csv (100,000 rows each, server-side $select of 8 columns, ordered by :id), results/pull.json
suppressMessages({ library(curl); library(jsonlite); library(digest) })
UA <- "research-portfolio (Rishit Raj Mathur)"
BASE <- "https://data.texas.gov/resource/naix-2893"
COLS <- "taxpayer_number,location_number,location_county,obligation_end_date_yyyymmdd,responsibility_begin_date_yyyymmdd,responsibility_end_date_yyyymmdd,liquor_receipts,total_receipts"
PAGE <- 100000
dir.create("data", showWarnings = FALSE); dir.create("results", showWarnings = FALSE)

fetch <- function(url, dest, tries = 5) {
  for (k in seq_len(tries)) {
    ok <- tryCatch({ h <- new_handle(useragent = UA, timeout = 300); curl_download(url, dest, handle = h); TRUE }, error = function(e) FALSE)
    if (ok) return(invisible(TRUE)); Sys.sleep(5 * k)
  }
  stop("download failed: ", url)
}
count <- function() { f <- tempfile(); fetch(paste0(BASE, ".json?$select=count(*)"), f); as.integer(fromJSON(f)[[1]]) }

n0 <- count(); parts <- ceiling(n0 / PAGE); files <- list()
for (i in seq_len(parts) - 1) {
  name <- sprintf("part_%03d.csv", i); dest <- file.path("data", name)
  url <- sprintf("%s.csv?$select=%s&$order=:id&$limit=%d&$offset=%d", BASE, COLS, PAGE, i * PAGE)
  if (!file.exists(dest)) { fetch(URLencode(url), dest); Sys.sleep(1) }
  files[[name]] <- list(url = url, bytes = file.size(dest), sha256 = digest(dest, algo = "sha256", file = TRUE))
}
n1 <- count()
stopifnot(n0 == n1)   # the table did not change while we were paging
rows <- sum(sapply(file.path("data", names(files)), function(f) length(readLines(f)) - 1))
stopifnot(rows == n0)
write_json(list(pulled = as.character(Sys.Date()), rows = n0, source = "https://data.texas.gov/resource/naix-2893", files = files), "results/pull.json", auto_unbox = TRUE, pretty = TRUE)
cat("rows", n0, "parts", parts, "\n")
