# Data

Everything under `data/raw/` and `data/processed/` is downloaded or generated, and git-ignored. Recreate it
with `make data` (= `fraudrt data download && fraudrt data prepare && fraudrt data info`).

## Sources

The exact URLs, sizes and md5s live in `src/fraudrt/data/sources.py`. Files are saved under fixed names in
`data/raw/`.

| local name | what it is | URL | bytes | md5 |
|---|---|---|---|---|
| `zenodo_v7.csv` | Zenodo record 21511985 (v7). **Canonical modeling data**: 56,962 January-2026 rows, 98 frauds | `https://zenodo.org/records/21511985/files/fraud_tests_export_20260501_080333%20(1).csv?download=1` | 20,064,594 | `bcb32d96a6c3eaf38c7115f5de1bf34f` |
| `zenodo_v5.csv` | Zenodo record 20359708 (v5, the originally linked version): the same January rows plus 432 April-May demo-API rows | `https://zenodo.org/records/20359708/files/fraud_tests_export_20260501_080333.csv?download=1` | 21,230,864 | `856540b34eb427697c824d19b255236d` |
| `zenodo_v7_README.txt` | README of v7 | `https://zenodo.org/records/21511985/files/README.txt?download=1` | 21,947 | `f421253eca244c585420c6e36626e0d9` |
| `zenodo_v5_README.txt` | README of v5 | `https://zenodo.org/records/20359708/files/README.txt?download=1` | 21,520 | `8f2f624e4c63da0aba44b17c482f4a3e` |
| `ulb_creditcard.csv` | ULB credit-card fraud data: 284,807 rows, 492 frauds | `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv` | 150,828,752 | `e90efcb83d69faf99fcab8b0255024de` |

Keep the percent-encoding in the v7 URL: the file name contains a space and parentheses.

How `fraudrt data download` fetches them:

- One file at a time. A concurrent download truncated a file during planning.
- Each file goes to `<name>.part`, is checked for size and md5, then renamed atomically. A file that is
  already present and verified is not downloaded again, so `make data` is safe to re-run offline.
- 3 attempts with exponential backoff, and a generic User-Agent.
- `fraudrt data download --only zenodo_v7.csv` fetches one file. `--force` re-downloads.
- `fraudrt data info` prints the md5 status of every raw file and the split counts of the processed files.
  It exits 1 if anything is missing or wrong.

### ULB fallback

If the ULB CSV cannot be downloaded, `download` falls back to the OpenML ARFF copy
`https://www.openml.org/data/download/1673544/phpKo8OWT` (150,829,308 bytes), saved as
`data/raw/ulb_creditcard.arff`. Its bytes differ from the CSV, so it has no md5. Only the size is checked at
download. The loader parses it from `@data` with `quotechar="'"` and then checks the content: 284,807 rows,
492 frauds, and the CSV's column order (`Time, V1..V28, Amount, Class`). The CSV is read only if its md5 verifies, so a damaged
CSV is never used, with or without the fallback.

## Canonical frame

`fraudrt data prepare` writes `data/processed/ulb.parquet`, `data/processed/zenodo_v7.parquet` and
`data/processed/manifest.json` (rows, frauds and md5 per file). Both datasets get the same columns:

| column | type | ULB | Zenodo v7 |
|---|---|---|---|
| `transaction_id` | str | `ULB-{row:06d}` (CSV row number) | the file's `transaction_id` (15 characters: `TXN` + 12 alphanumerics) |
| `event_time` | float, epoch s, UTC | `1377993600 + Time`. This anchor (2013-09-01T00:00Z) is **nominal**: ULB only gives seconds since the first transaction | `time_value` (already a Unix epoch) |
| `amount` | float | `Amount` | `amount` |
| `v1..v28` | float | `V1..V28` | `v1..v28` |
| `label` | int8 | `Class` | `is_fraud` |
| `split` | str | see below | see below |

- **Zenodo rows are re-sorted.** The file is newest-first and has 562 tied times, so prepare does a stable
  sort by (event_time, transaction_id).
- **`ip_address` is dropped on load.** The audit only counts addresses and never writes one out.
- **Zenodo's `meta_*` columns** (`meta_fraud_probability`, `meta_risk_level`, `meta_confidence`,
  `meta_recommendation`, `meta_response_time_ms`, `meta_timestamp`) hold the original system's outputs.
  They are kept for the audit and the incumbent comparison only. The features come from an allow-list
  (`v1..v28, amount`; `src/fraudrt/features.py`) that is asserted disjoint from a forbidden set.
- `prepare` also writes `tests/fixtures/zenodo_v5_extras.csv` and the three `examples/*.json` payloads (see
  below).

## Time splits

The intervals are half-open, and `prepare` asserts these counts (`src/fraudrt/data/splits.py`):

| dataset | train | val | test |
|---|---|---|---|
| ULB (by `Time`) | 0-33 h: 167,622 rows / 360 frauds | 33-40 h: 57,243 / 55 | 40-48 h: 59,942 / 77 |
| Zenodo v7 (UTC days) | Jan 1-17: 31,395 / 53 | Jan 18-24: 12,826 / 26 | Jan 25-31: 12,741 / 19 |

The ULB test split is a single 8-hour window with 77 frauds. Every result on it inherits that small sample
(see the limitations in the top-level README).

## Fixture and examples (committed, derived)

- **`tests/fixtures/zenodo_v5_extras.csv`:** the 432 non-January v5 rows: 423 PaySim-layout rows and
  9 rounded copies of ULB row 0. Only id, time, inputs and label are kept. IP addresses and the incumbent's
  outputs are removed, and the file carries a CC BY 4.0 attribution header. The API tests use it as
  malformed input: as-is, all 432 rows get 422.
- **`examples/`:** the curl payloads.
  - `v5_paysim_422.json`: a PaySim row as-is. Expect 422 (event_time and |v| out of bounds).
  - `v5_paysim_ood.json`: the v2 = v3 = 181 PaySim row with its time moved into January 2026. Expect 200,
    REVIEW, kind OOD (RANGE, ZERO_PADDED).
  - `ulb_test_fraud.json`: a ULB test-split fraud. Expect BLOCK.

## Licences

- **Zenodo records 21511985 (v7) and 20359708 (v5):** Creative Commons Attribution 4.0 (CC BY 4.0).
  The fixture is a modified excerpt of v5 and says so in its header.
- **ULB credit-card data:** Open Database License (ODbL) for the database and Database Contents License
  (DbCL) for its contents, as listed on Kaggle ("Credit Card Fraud Detection", Machine Learning Group, ULB).
  We download the CSV from a TensorFlow mirror instead (Kaggle needs a login). It has the release's 284,807
  rows and 492 frauds; we have not compared it byte for byte with a Kaggle download. We treat it as the
  same data under the same licence.

## Citations

Copy these as written. **The first author's surname is spelled differently in the two Zenodo versions**
(Rashid in v7, Rashed in v5). Each citation keeps the spelling of the record it cites.

- **Modeling data (v7):** Fatah & Rashid (2026), *A Deployment-Derived Online Banking Fraud Detection
  Inference-Log Dataset from a Live Cloud-Based Deep Learning System*, Zenodo, doi:10.5281/zenodo.21511985.
- **Fixture and the v5 ≡ v7 proof only (v5):** Fatah & Rashed (2026), *A Production-Collected Online Banking
  Fraud Detection Dataset from a Live Cloud-Based Deep Learning System*, doi:10.5281/zenodo.20359708.
  Concept DOI 10.5281/zenodo.20030064; CC BY 4.0.
- **ULB:** cite the papers that the dataset's Kaggle page asks for, among them Dal Pozzolo et al. 2015
  (IEEE SSCI, doi:10.1109/SSCI.2015.33) and Dal Pozzolo et al. 2014 (ESWA 41(10),
  doi:10.1016/j.eswa.2014.02.026). Licence ODbL / DbCL
  (Kaggle).

The full literature list is in `reports/report_skeleton.md`.

## Never commit

- **`data/raw/`:** the downloads. The ULB CSV is 151 MB, over GitHub's 100 MB file limit. The Zenodo
  files contain IP addresses.
- **`data/processed/`:** regenerated by `fraudrt data prepare`.
- **`*.part`:** interrupted downloads.
- **`models/` and `var/`:** trained artifacts and the SQLite databases. The databases contain scored
  transactions and analyst feedback.

All of these are in `.gitignore`. The derived fixture and examples above are small, contain no IP addresses,
and are meant to be committed.
