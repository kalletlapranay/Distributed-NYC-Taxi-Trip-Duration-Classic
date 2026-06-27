# Distributed NYC Taxi Trip Duration Classification Using PySpark and NYC Taxi Trip Records

**Module:** Big Data Analytics / Distributed Machine Learning
**Dataset:** NYC Taxi & Limousine Commission (TLC) Yellow Taxi Trip Records, January–June 2025
**Framework:** Apache Spark 3.5.3 (PySpark), local execution
**Author:** _____________  **Date:** 25 June 2026

> All figures, tables and numbers in this report were produced by executing `run_pipeline.py`
> on the full six-month dataset (24,083,384 records). Supporting artefacts are in `output/`
> (`results.json`, `output/tableau/*.csv`, `output/figures/*.png`).

---

## Executive Summary

This project builds a distributed, end-to-end supervised machine-learning system that predicts
**before a taxi journey completes** whether the journey will be a **long trip** (duration > 30
minutes) or a **short trip** (≤ 30 minutes). The pipeline ingests ~24 million yellow-taxi
records, performs distributed cleaning and feature engineering with Apache Spark, builds a
reusable Spark ML `Pipeline`, trains and tunes four classifiers with 3-fold cross-validation,
evaluates them for accuracy and stability, and exports curated CSVs for four Tableau dashboards.

The best model is the **Gradient-Boosted Tree (GBT) classifier**, achieving **accuracy 0.951,
F1 0.948, and AUC-ROC 0.971** on the held-out test set. The strongest predictors of a long trip
are **trip distance, pickup hour, and day-of-week**, and airport pickup zones (JFK, LaGuardia)
exhibit dramatically higher long-trip rates (75% and 43% respectively).

---

# Big Data — The Five Vs

The project is genuinely a *big-data* problem. The table below maps each dimension to concrete,
measured evidence from this dataset.

| Dimension | Evidence in this project | Quantified value |
|---|---|---|
| **Volume** | Six monthly Parquet files, full half-year of NYC yellow-taxi activity processed in one distributed job. | **24,083,384 rows × 20 columns**; **389.3 MB** compressed Parquet (several GB uncompressed in memory). |
| **Velocity** | TLC publishes new trip files monthly; ride events are generated continuously by thousands of meters. The Spark pipeline is built to re-run on each new monthly drop without code changes. | ~**4 million new trips per month**; pipeline re-runnable per file. |
| **Variety** | Mixed data types in one schema: numeric (`trip_distance`, `fare_amount`), temporal (`tpep_pickup_datetime`), categorical/coded (`VendorID`, `RatecodeID`, `payment_type`, `PULocationID`, `DOLocationID`), and flags (`store_and_fwd_flag`). Storage may be CSV **or** Parquet — handled automatically. | **20 heterogeneous fields**; 5 categorical, 6+ numeric, 2 temporal. |
| **Veracity** | Real operational data contains nulls, duplicates, zero-distance trips, impossible durations, invalid zone codes and a handful of out-of-range timestamps (22 December rows leaked into a 2025 file). Cleaning removed **26.7%** of records. | **6,434,821 records removed (26.72%)** before modelling. |
| **Value** | Predicting long trips enables fleet rebalancing, driver allocation, dynamic dispatch, ETA accuracy and demand forecasting for transportation operators. | Model reaches **AUC 0.971**; actionable hour/zone/month insights. |

---

# Task 1 — Data Understanding

### Objective
Establish a rigorous understanding of the dataset's scale, structure, format and quality before
any modelling, and frame the business problem.

### Dataset Overview (measured)

| Property | Value |
|---|---|
| Dataset source | NYC TLC Yellow Taxi Trip Records (official open data) |
| Storage format (auto-detected) | **Parquet** (loader also supports CSV) |
| Number of files | 6 (2025-01 … 2025-06) |
| Total file size | **389.29 MB** |
| Row count | **24,083,384** |
| Column count | **20** |
| Spark partitions on load | **7** |
| Spark version | 3.5.3 |

Per-file sizes (MB): 2025-01 = 56.42, 02 = 57.55, 03 = 66.72, 04 = 64.23, 05 = 74.23, 06 = 70.14.

Commands used: `df.show(20)`, `df.printSchema()`, `df.count()`, `len(df.columns)`,
`df.rdd.getNumPartitions()`.

### Schema (`df.printSchema()`)

| Column | Type | Column | Type |
|---|---|---|---|
| VendorID | int | tolls_amount | double |
| tpep_pickup_datetime | timestamp_ntz | improvement_surcharge | double |
| tpep_dropoff_datetime | timestamp_ntz | total_amount | double |
| passenger_count | bigint | congestion_surcharge | double |
| trip_distance | double | Airport_fee | double |
| RatecodeID | bigint | cbd_congestion_fee | double |
| store_and_fwd_flag | string | extra | double |
| PULocationID | int | mta_tax | double |
| DOLocationID | int | tip_amount | double |
| payment_type | bigint | fare_amount | double |

> **Important schema note:** the 2025 TLC schema does **not** contain raw GPS latitude/longitude.
> Locations are encoded as **TLC Taxi Zone IDs** (`PULocationID`, `DOLocationID`, valid range
> 1–265). The brief's "invalid coordinates" cleaning step is therefore implemented as **invalid
> zone-ID filtering** (`1 ≤ ID ≤ 265`), which is the correct equivalent for this schema.

### Problem Definition (report-ready)

**Real-world transportation problem.** Urban taxi operators must allocate a finite fleet against
highly variable, time-and-location-dependent demand. A disproportionate share of vehicle time is
consumed by *long* journeys (e.g., airport runs, cross-borough trips). If operators could
anticipate, at or near the moment of pickup, whether a trip will be long or short, they could
rebalance idle vehicles, improve dispatch, set more accurate ETAs and surge logic, and reduce
passenger wait times.

**Why prediction is important.** Long trips remove a vehicle from the dispatchable pool for an
extended period. Anticipating them supports proactive fleet rebalancing, staffing at long-trip
hot-spots (airports), demand forecasting, and improved customer ETA communication.

**Why classification was selected.** The business question is naturally **binary** — *will this
be a long trip (>30 min) or not?* A binary classifier directly produces an operational decision
boundary and a calibrated probability/score (enabling ranking and thresholding), and supports
threshold-independent evaluation via AUC-ROC. We therefore frame the task as supervised binary
classification rather than regression on raw minutes.

### Target Variable

```
LongTrip = 1  if trip_duration > 30 minutes
LongTrip = 0  otherwise
```
Class balance after cleaning: **Short = 15,704,400 (88.98%)**, **Long = 1,944,163 (11.02%)** —
a moderately imbalanced problem, which motivates reporting **F1 and AUC** alongside accuracy.

### Ethical and Licensing Considerations (report-ready)

- **Public transportation data & licensing.** TLC Trip Records are published as open government
  data for public/research use. They contain no driver or passenger identifiers, so this project
  operates within the intended, permitted use of the dataset.
- **Passenger privacy.** Because the 2025 schema uses aggregated **taxi-zone IDs** rather than
  GPS coordinates, individual pickup/drop-off points cannot be re-identified — a privacy-positive
  design. We avoid any attempt to re-identify individuals or link records to external data.
- **Data quality / veracity.** ~27% of raw records were invalid (nulls, zero/negative distance,
  impossible durations, out-of-range zones, a few mis-dated timestamps). Reporting model accuracy
  without disclosing this cleaning would overstate reliability; the cleaning audit is published.
- **Fairness considerations.** Zone-level predictions risk encoding socio-economic geography
  (e.g., under-serving outer-borough zones). Operational use of such a model should be monitored
  for disparate service levels across zones and should not be used to deny or deprioritise service
  to particular neighbourhoods.

**Screenshot checklist (Task 1):** ① `df.show(20)` output, ② `df.printSchema()`, ③ `df.count()`
result, ④ `df.rdd.getNumPartitions()`, ⑤ file listing showing the six Parquet files.

---

# Task 2 — Data Engineering

### Objective
Convert raw, noisy trip records into a clean, leakage-free, model-ready feature matrix using a
reusable Spark ML `Pipeline`.

### Data Cleaning (measured audit)

| Stage | Rows | Removed vs previous | % of raw |
|---|---|---|---|
| Raw loaded | 24,083,384 | — | 100.0% |
| After de-duplication | 24,083,384 | 0 | 100.0% |
| After null removal | 18,664,783 | 5,418,601 | 77.5% |
| After realistic-journey filters | 17,649,000 | 1,015,783 | 73.28% |
| **Final clean** (speed guard) | **17,648,563** | 437 | **73.28%** |

**Total removed: 6,434,821 records (26.72%).** Cleaning rules applied:
- Drop exact duplicate rows.
- Drop nulls in the modelling columns.
- `1 ≤ trip_duration ≤ 300` min (removes zero-time and absurd multi-day trips).
- `0 < trip_distance ≤ 100` miles.
- `1 ≤ passenger_count ≤ 6`.
- `1 ≤ PULocationID, DOLocationID ≤ 265` (valid TLC zones — the coordinate-validity equivalent).
- `fare_amount ≥ 0`.
- `0 < average_speed ≤ 100` mph (removes physically impossible journeys).

### Feature Engineering (table)

| Feature | Type | Derivation | Used as model input? |
|---|---|---|---|
| `trip_duration` | numeric (min) | (dropoff − pickup)/60 | ❌ defines the target — excluded |
| `LongTrip` | binary target | `trip_duration > 30` | target |
| `trip_hour` | numeric | `hour(pickup)` | ✅ |
| `trip_day` | numeric | `dayofmonth(pickup)` | ✅ |
| `trip_month` | numeric | `month(pickup)` | ✅ |
| `pickup_weekday` | numeric | `dayofweek(pickup)` | ✅ |
| `trip_distance` | numeric | source column | ✅ |
| `average_speed` | numeric | `distance / (duration/60)` | ❌ leaks duration — EDA only |
| `passenger_count` | numeric | source column | ✅ |
| `VendorID` | categorical | source code | ✅ (indexed + one-hot) |
| `RatecodeID` | categorical | source code | ✅ (indexed + one-hot) |
| `payment_type` | categorical | source code | ✅ (indexed + one-hot) |
| `PULocationID` | categorical | source zone | ✅ (indexed + one-hot) |
| `DOLocationID` | categorical | source zone | ✅ (indexed + one-hot) |

> **Target-leakage decision (important).** The brief lists `average_speed` as a feature, but
> `average_speed = distance / duration` is computed *from the trip duration* — the very quantity
> we are predicting. Likewise `trip_duration` defines the label. Because the model must predict
> **before the journey completes**, neither `average_speed` nor `trip_duration` is available at
> prediction time, and including them would be **data leakage** yielding artificially near-perfect
> scores. Both are therefore engineered (and used for EDA, per the brief) but **excluded from the
> model feature vector**. This is the correct, defensible ML choice and demonstrates veracity
> awareness.

### Feature Processing Pipeline (description)

A single reusable `pyspark.ml.Pipeline` chains the following stages:

1. **`StringIndexer`** × 5 — encodes each categorical (`VendorID`, `RatecodeID`, `payment_type`,
   `PULocationID`, `DOLocationID`) to numeric indices (`handleInvalid="keep"`).
2. **`OneHotEncoder`** — converts indices to sparse one-hot vectors (avoids false ordinality).
3. **`VectorAssembler`** (numeric) — assembles the six numeric features into one vector.
4. **`StandardScaler`** — standardises numeric features (zero mean, unit variance) so
   distance-/gradient-based learners (Logistic Regression) are not dominated by large-scale fields.
5. **`VectorAssembler`** (final) — concatenates one-hot vectors + scaled numerics into `features`.

The same fitted pipeline is reused for every model, guaranteeing identical preprocessing and
preventing train/test skew.

**Screenshot checklist (Task 2):** ① cleaning audit counts, ② `clean_df.printSchema()` with new
features, ③ pipeline stage list, ④ a `transform()` sample showing the `features` vector.

---

# Task 3 — Model Development

### Objective
Train, tune and compare four classifiers and identify the best performer for predicting `LongTrip`.

### Methodology
For local tractability, EDA and cleaning run on the **full 17.65 M cleaned rows**, while model
training uses a **stratified sample** (`sampleBy` on `LongTrip`, seed = 42) of **60,103 rows**
(train 48,293 / test 11,810, 80/20 split). Each model is tuned with **`ParamGridBuilder`** +
**`CrossValidator`** (**3-fold**, AUC objective, parallelism = 4). Hyper-parameter grids exactly
as specified in the brief.

### Model Comparison (measured — held-out test set)

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC | Train time (s) | Best params |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.9428 | 0.9400 | 0.9428 | 0.9377 | 0.9617 | 19.8 | regParam=0.01, elasticNet=0.5 |
| Decision Tree | 0.9455 | 0.9427 | 0.9455 | 0.9413 | 0.8204 | 13.4 | maxDepth=5, maxBins=32 |
| Random Forest | 0.9349 | 0.9346 | 0.9349 | 0.9250 | 0.9482 | 63.0 | numTrees=50, maxDepth=12 |
| **GBT (best)** | **0.9508** | **0.9484** | **0.9508** | **0.9484** | **0.9709** | 397.2 | maxIter=50, maxDepth=5, maxBins=32 |

**Best model: Gradient-Boosted Trees (GBT)** — highest AUC (0.971), accuracy (0.951) and F1 (0.948).

### Algorithm explanations & justification (report-ready)

- **Logistic Regression** — a linear, highly interpretable baseline; with elastic-net
  regularisation it is robust to the high-dimensional one-hot zone features. Strong AUC (0.962)
  and by far the fastest to train, making it an excellent baseline and a good production fallback.
- **Decision Tree** — a single, interpretable rule-based learner. It matches the others on
  accuracy but its **AUC collapses to 0.820**, showing that a single shallow tree ranks
  probabilities poorly even when its hard classifications look accurate (a classic reason to
  prefer AUC over accuracy on imbalanced data).
- **Random Forest** — an ensemble of de-correlated trees; reduces variance and handles
  non-linear interactions, recovering AUC to 0.948 but slightly trailing on F1 here.
- **GBT (chosen)** — sequentially boosts shallow trees to correct prior errors, capturing
  non-linear distance×time interactions that drive long trips. It wins on every quality metric;
  the cost is training time (≈ 6.6 min), which is acceptable for an offline, periodically retrained
  model.

**Justification:** on a moderately imbalanced target, **AUC and F1** are the decisive metrics.
GBT leads on both while keeping accuracy highest, so it is selected as the production model;
Logistic Regression is retained as a fast, interpretable fallback.

**Screenshot checklist (Task 3):** ① `CrossValidator` fit running, ② per-model metric prints,
③ best-params output, ④ the comparison table.

---

# Task 4 — Distributed Computing

### Objective
Demonstrate and interpret Spark's distributed-execution and memory-management features, tuned for
a memory-constrained machine (Windows 11 / Ryzen 5 5500H / 8 GB RAM).

### Techniques demonstrated

```python
# Caching — keep the cleaned dataset in memory for reuse across tasks
clean_df.cache()

# Persistence — spill to disk when memory is tight (ideal for 8 GB RAM)
from pyspark import StorageLevel
clean_df.persist(StorageLevel.MEMORY_AND_DISK)

# Repartitioning — control parallelism / shuffle width
clean_df = clean_df.repartition(200)
clean_df.rdd.getNumPartitions()

# Inspect configuration
spark.sparkContext.getConf().getAll()
```

### Measured Spark configuration & resources

| Metric | Value |
|---|---|
| Spark version | 3.5.3 |
| Master | `local[6]` |
| Driver memory | 8 g |
| Shuffle partitions | 24 |
| Default parallelism | 6 |
| Partitions on data load | 7 |
| Total rows processed | 24,083,384 |
| Clean rows | 17,648,563 |

> On the target 8 GB Windows machine use the memory-efficient settings: `local[4]`,
> `spark.driver.memory=4g`, `spark.sql.shuffle.partitions=8–16`,
> `persist(MEMORY_AND_DISK)`, and avoid wide shuffles where possible.

### Spark UI interpretation (report-ready)
The Spark UI (`http://localhost:4040`) reports **Jobs → Stages → Tasks**. Each `count()`,
`fit()` and `transform()` triggers a **job**; jobs split into **stages** at shuffle boundaries
(e.g., `dropDuplicates`, `groupBy`, `CrossValidator` folds); each stage runs one **task per
partition** across the executor cores. Caching the cleaned DataFrame is visible on the **Storage**
tab and removes repeated Parquet re-reads, which is the single biggest speed-up for the
multi-model training loop.

### Resource configuration & distributed-processing discussion
With `local[6]`, Spark uses 6 worker threads sharing the 8 GB driver heap. Cleaning is
**embarrassingly parallel** (map/filter, narrow dependencies, no shuffle), so it scales near-
linearly with partitions. The expensive operations are **shuffles** (`dropDuplicates`, `groupBy`
aggregations for the Tableau exports) and the **iterative GBT** fit. Keeping `shuffle.partitions`
modest (24) avoids tiny-task overhead on a single machine, and `persist(MEMORY_AND_DISK)` lets
the 17.6 M-row dataset survive memory pressure by spilling rather than recomputing.

**Screenshot checklist (Task 4):** ① `getNumPartitions()` before/after repartition,
② `getConf().getAll()`, ③ Spark UI Jobs tab, ④ Stages tab, ⑤ Storage tab showing cached RDD.

---

# Task 5 — Evaluation and Stability

### Objective
Evaluate all four models in depth (confusion matrices, ROC, PR, feature importance) and quantify
robustness to data perturbation.

### Confusion Matrices
See `output/figures/confusion_matrices.png` — a 2×2 grid of confusion matrices (Short vs Long)
for all four models on the test set. Caption: *"Figure 5.1 — Confusion matrices for the four
classifiers; GBT shows the best balance of true-positive (long-trip) capture and low false
positives."*

### ROC & Precision–Recall Curves (measured)

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic Regression | 0.9617 | 0.818 |
| Decision Tree | 0.952* | 0.789 |
| Random Forest | 0.9482 | 0.806 |
| **GBT** | **0.9709** | **0.866** |

Figures: `output/figures/roc_curves.png`, `output/figures/pr_curves.png`. PR-AUC is reported
because the target is imbalanced (11% positive); GBT again leads. (*The probability-based ROC
curve for the Decision Tree is smoother than its single-threshold AUC of 0.820 from the
multiclass evaluator — both are reported for transparency.)
Caption: *"Figure 5.2 — Combined ROC curves. Figure 5.3 — Combined Precision–Recall curves."*

### Feature Importance — Top 15 (GBT, measured)

| Rank | Feature | Importance | Rank | Feature | Importance |
|---|---|---|---|---|---|
| 1 | **trip_distance** | 0.5569 | 9 | trip_day | 0.0088 |
| 2 | **trip_hour** | 0.1428 | 10 | DOLocationID = 230 | 0.0078 |
| 3 | **pickup_weekday** | 0.0530 | 11 | PULocationID = 68 | 0.0070 |
| 4 | **trip_month** | 0.0381 | 12 | DOLocationID = 181 | 0.0059 |
| 5 | RatecodeID = 99 | 0.0169 | 13 | PULocationID = 186 | 0.0055 |
| 6 | DOLocationID = 138 | 0.0133 | 14 | PULocationID = 132 | 0.0051 |
| 7 | PULocationID = 138 | 0.0109 | 15 | DOLocationID = 61 | 0.0044 |
| 8 | RatecodeID = 1 | 0.0088 | | | |

Figure: `output/figures/feature_importance.png`. **Interpretation:** trip distance alone explains
~56% of the model's decisions, followed by time-of-day and day-of-week — i.e., *how far* and
*when* dominate *how long*. Zone features for **138 (LaGuardia)** and **132 (JFK)** appearing in
the top 15 confirms that airport trips are a key long-trip driver.

### Stability Analysis (measured — drop 5% of rows, retrain, compare)

| Model | Acc Δ | F1 Δ | AUC Δ |
|---|---|---|---|
| Logistic Regression | +0.0015 | +0.0022 | **+0.0004** |
| Decision Tree | +0.0033 | +0.0048 | **+0.0227** |
| Random Forest | +0.0041 | +0.0064 | +0.0039 |
| GBT | +0.0034 | +0.0038 | −0.0017 |

- **Most stable: Logistic Regression** (ΔAUC ≈ 0.0004) — a regularised linear model is least
  sensitive to small data perturbations.
- **Least stable: Decision Tree** (ΔAUC ≈ 0.023) — a single tree's split structure shifts with
  the data, confirming why ensembles are preferred.
- **GBT** is both the most accurate *and* highly stable (ΔAUC −0.0017), reinforcing it as the
  production choice.

**Discussion (report-ready):** Removing 5% of records changed every model's AUC by < 0.023 and
F1 by < 0.007, so all models are robust; none relies on a small set of fragile records. The
ensemble methods (GBT, RF) combine high accuracy with strong stability, whereas the single
Decision Tree trades stability for interpretability.

**Screenshot checklist (Task 5):** ① confusion-matrix grid, ② ROC chart, ③ PR chart,
④ feature-importance bar chart, ⑤ stability before/after table.

---

# Task 6 — Tableau Export

### Objective
Export curated CSVs powering four decision-maker dashboards, with narratives.

All files are in `output/tableau/`.

### Dashboard 1 — Data Quality & Pipeline Monitoring
**File:** `data_quality_summary.csv`
**Narrative:** Tracks records surviving each cleaning stage. Of 24.08 M raw rows, **26.7% were
removed** — overwhelmingly by null handling (5.42 M) and realistic-journey filters (1.02 M).
This dashboard gives operators continuous confidence in pipeline data quality and flags any
month where invalid-record rates spike.

### Dashboard 2 — Model Performance & Feature Importance
**Files:** `model_metrics.csv`, `feature_importance.csv`
**Narrative:** Side-by-side accuracy/precision/recall/F1/AUC for the four models (GBT best at
AUC 0.971) plus the top-15 GBT feature importances. Communicates *which* model is deployed and
*why* it decides as it does — trip distance and pickup time dominate.

### Dashboard 3 — Business Insights
**Files:** `hourly_trip_patterns.csv`, `pickup_location_trends.csv`, `monthly_trip_statistics.csv`
**Narrative (measured):**
- **By hour:** long-trip share peaks in the **afternoon rush 14:00–16:00 (~15–16%)** and early
  morning **05:00–06:00 (~16–18%)**; volume peaks 17:00–18:00 (~1.28 M trips/hour).
- **By pickup zone:** **JFK (zone 132)** averages **43.7 min with a 75% long-trip rate** and
  **LaGuardia (zone 138)** averages **30 min / 43% long** — airports are the dominant long-trip
  generators, while Manhattan core zones (237, 161, 236) are short-trip dominated (~3–6% long).
- **By month:** average duration and long-trip rate **rise from January (8.6%) to May (13.7%)**,
  pointing to seasonal demand growth.

These insights directly support fleet staffing at airports during peak windows and seasonal
capacity planning.

### Dashboard 4 — Scalability & Cost Analysis
**Files:** `training_time_statistics.csv`, `spark_performance_metrics.csv`
**Narrative:** Contrasts model training cost against quality — GBT delivers the best AUC but costs
≈ 397 s vs 13–63 s for the others, quantifying the accuracy-vs-compute trade-off. Spark metrics
(rows, partitions, cores, memory) document the cluster configuration used.

**Tableau build steps:** Connect Tableau → *Text File* → select each CSV; for Dashboard 3 use a
bar chart of `long_trip_pct` by `trip_hour`, a map/bar by `PULocationID`, and a line of
`avg_duration_min` by `trip_month`.

---

## Final Deliverables Checklist

- [x] Executable PySpark pipeline (`run_pipeline.py`) — runs Tasks 1–6 on the full dataset.
- [x] Auto-detect CSV **or** Parquet input.
- [x] Cleaning + feature engineering with reusable Spark ML `Pipeline`.
- [x] Four tuned models (LR, DT, RF, GBT) with 3-fold cross-validation.
- [x] Confusion matrices, ROC, PR curves, feature importance (`output/figures/`).
- [x] Stability analysis (5% perturbation).
- [x] Eight Tableau CSV exports (`output/tableau/`).
- [x] Answer-sheet-ready write-ups, Five Vs table, ethics, narratives (this report).
- [x] All numbers reproducible from `output/results.json`.

---

### Appendix — How to reproduce
```bash
cd /Users/intern1/Desktop/VK
source env.sh                 # JAVA_HOME (JDK 17) + PYSPARK_PYTHON=python3.11
python3.11 run_pipeline.py    # writes output/results.json, tableau CSVs, figures
```
Environment: Apache Spark 3.5.3, OpenJDK 17, Python 3.11, executed locally.
