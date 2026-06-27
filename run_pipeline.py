"""
Master pipeline for: Distributed NYC Taxi Trip Duration Classification (PySpark)
Runs every task end-to-end against the real parquet data and captures:
  - EDA stats           -> output/results.json
  - Cleaning audit      -> output/tableau/data_quality_summary.csv
  - Model metrics       -> output/tableau/model_metrics.csv
  - Feature importance  -> output/tableau/feature_importance.csv
  - Business CSVs       -> output/tableau/*.csv
  - Figures (PNG)       -> output/figures/*.png
This produces the ground-truth numbers that the six notebooks reference.
"""
import os, json, time, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import DoubleType
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import (LogisticRegression, DecisionTreeClassifier,
                                       RandomForestClassifier, GBTClassifier)
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.evaluation import (BinaryClassificationEvaluator,
                                   MulticlassClassificationEvaluator)

BASE = "/Users/intern1/Desktop/VK"
DATA_GLOB = f"{BASE}/nyctaxidata/yellow_tripdata_2025-*.parquet"
FIG = f"{BASE}/output/figures"
TAB = f"{BASE}/output/tableau"
SEED = 42
MODEL_SAMPLE = 60000           # stratified sample size target for CV (local-friendly)
results = {}

# ----------------------------------------------------------------------------
spark = (SparkSession.builder.appName("NYC_Taxi_LongTrip")
         .master("local[6]")
         .config("spark.driver.memory", "8g")
         .config("spark.sql.shuffle.partitions", "24")
         .config("spark.ui.showConsoleProgress", "false")
         .config("spark.sql.session.timeZone", "UTC")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
print("Spark version:", spark.version)

# ============================ TASK 1: DATA UNDERSTANDING =====================
def load_any(path_glob):
    """Auto-detect CSV vs Parquet."""
    files = sorted(glob.glob(path_glob.replace("parquet", "*")))
    parquet = [f for f in files if f.endswith(".parquet")]
    csv = [f for f in files if f.endswith(".csv")]
    if parquet:
        return spark.read.parquet(*parquet), "parquet", parquet
    elif csv:
        return spark.read.option("header", True).option("inferSchema", True).csv(*csv), "csv", csv
    raise FileNotFoundError(path_glob)

df, fmt, files = load_any(DATA_GLOB)
df = df.cache()
total_rows = df.count()
ncols = len(df.columns)
nparts = df.rdd.getNumPartitions()
file_sizes = {os.path.basename(f): round(os.path.getsize(f)/1024/1024, 2) for f in files}
schema_list = [(f.name, f.dataType.simpleString()) for f in df.schema.fields]

print(f"rows={total_rows:,} cols={ncols} parts={nparts} fmt={fmt}")
results["task1"] = {
    "storage_format": fmt,
    "num_files": len(files),
    "file_sizes_mb": file_sizes,
    "total_file_size_mb": round(sum(file_sizes.values()), 2),
    "row_count": total_rows,
    "column_count": ncols,
    "num_partitions": nparts,
    "schema": schema_list,
    "spark_version": spark.version,
}

# ============================ TASK 2: DATA ENGINEERING =======================
audit = []
def step(name, frame):
    c = frame.count()
    audit.append({"stage": name, "rows": c})
    print(f"[clean] {name}: {c:,}")
    return c

raw_n = step("raw_loaded", df)

# drop exact duplicates
d1 = df.dropDuplicates()
step("after_dedup", d1)

# trip_duration in minutes + LongTrip target
d2 = d1.withColumn(
    "trip_duration",
    (F.col("tpep_dropoff_datetime").cast("timestamp").cast("long")
     - F.col("tpep_pickup_datetime").cast("timestamp").cast("long")) / 60.0
)

# null handling on the columns we use
key_cols = ["VendorID", "RatecodeID", "payment_type", "PULocationID", "DOLocationID",
            "passenger_count", "trip_distance", "tpep_pickup_datetime", "tpep_dropoff_datetime"]
d3 = d2.dropna(subset=key_cols)
step("after_dropna", d3)

# realistic-journey filters (zone IDs replace lat/long; valid TLC zones 1..265)
clean = (d3
    .filter((F.col("trip_duration") >= 1) & (F.col("trip_duration") <= 300))
    .filter((F.col("trip_distance") > 0) & (F.col("trip_distance") <= 100))
    .filter((F.col("passenger_count") >= 1) & (F.col("passenger_count") <= 6))
    .filter((F.col("PULocationID") >= 1) & (F.col("PULocationID") <= 265))
    .filter((F.col("DOLocationID") >= 1) & (F.col("DOLocationID") <= 265))
    .filter(F.col("fare_amount") >= 0)
)
step("after_realistic_filters", clean)

# feature engineering
clean = (clean
    .withColumn("LongTrip", (F.col("trip_duration") > 30).cast("int"))
    .withColumn("trip_hour", F.hour("tpep_pickup_datetime"))
    .withColumn("trip_day", F.dayofmonth("tpep_pickup_datetime"))
    .withColumn("trip_month", F.month("tpep_pickup_datetime"))
    .withColumn("pickup_weekday", F.dayofweek("tpep_pickup_datetime"))
    .withColumn("average_speed", F.col("trip_distance") / (F.col("trip_duration") / 60.0))
)
# guard against absurd speeds
clean = clean.filter((F.col("average_speed") > 0) & (F.col("average_speed") <= 100))
clean_n = step("final_clean", clean)
clean = clean.cache()
clean.count()

pos = clean.filter(F.col("LongTrip") == 1).count()
neg = clean_n - pos
results["task2"] = {
    "audit": audit,
    "final_rows": clean_n,
    "removed_rows": raw_n - clean_n,
    "removed_pct": round(100*(raw_n - clean_n)/raw_n, 2),
    "long_trip_count": pos,
    "short_trip_count": neg,
    "long_trip_rate": round(100*pos/clean_n, 2),
}

# data_quality_summary.csv (Tableau dashboard 1)
import csv
with open(f"{TAB}/data_quality_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["stage", "rows", "rows_removed_vs_prev", "pct_of_raw"])
    prev = None
    for a in audit:
        removed = "" if prev is None else prev - a["rows"]
        w.writerow([a["stage"], a["rows"], removed, round(100*a["rows"]/raw_n, 2)])
        prev = a["rows"]

# ---------------- ML feature pipeline (shared) -----------------------------
cat_cols = ["VendorID", "RatecodeID", "payment_type", "PULocationID", "DOLocationID"]
num_cols = ["trip_distance", "trip_hour", "trip_day", "trip_month",
            "pickup_weekday", "passenger_count"]
# NOTE: trip_duration & average_speed deliberately EXCLUDED (target leakage).

indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in cat_cols]
encoder = OneHotEncoder(inputCols=[f"{c}_idx" for c in cat_cols],
                        outputCols=[f"{c}_oh" for c in cat_cols], handleInvalid="keep")
num_assembler = VectorAssembler(inputCols=num_cols, outputCol="num_vec")
scaler = StandardScaler(inputCol="num_vec", outputCol="num_scaled", withMean=True, withStd=True)
final_assembler = VectorAssembler(inputCols=[f"{c}_oh" for c in cat_cols] + ["num_scaled"],
                                  outputCol="features")
feature_stages = indexers + [encoder, num_assembler, scaler, final_assembler]
feature_pipeline = Pipeline(stages=feature_stages)

# ============================ TASK 3: MODEL DEVELOPMENT ======================
# stratified sample for tractable CV on a local machine
frac = min(1.0, MODEL_SAMPLE / clean_n)
sampled = clean.sampleBy("LongTrip", fractions={0: frac, 1: frac}, seed=SEED)
sampled = sampled.cache(); sampled_n = sampled.count()
print(f"model sample rows={sampled_n:,}")

feat_model = feature_pipeline.fit(sampled)
data = feat_model.transform(sampled).select("features", F.col("LongTrip").alias("label")).cache()
data.count()
train, test = data.randomSplit([0.8, 0.2], seed=SEED)
train = train.cache(); test = test.cache()
train.count(); test.count()

auc_eval = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
acc_eval = MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy")
f1_eval  = MulticlassClassificationEvaluator(labelCol="label", metricName="f1")
prec_eval= MulticlassClassificationEvaluator(labelCol="label", metricName="weightedPrecision")
rec_eval = MulticlassClassificationEvaluator(labelCol="label", metricName="weightedRecall")

def evaluate(pred):
    return {
        "accuracy": round(acc_eval.evaluate(pred), 4),
        "precision": round(prec_eval.evaluate(pred), 4),
        "recall": round(rec_eval.evaluate(pred), 4),
        "f1": round(f1_eval.evaluate(pred), 4),
        "auc": round(auc_eval.evaluate(pred), 4),
    }

lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=50)
dt = DecisionTreeClassifier(featuresCol="features", labelCol="label", seed=SEED)
rf = RandomForestClassifier(featuresCol="features", labelCol="label", seed=SEED)
gbt = GBTClassifier(featuresCol="features", labelCol="label", seed=SEED)

grids = {
    "LogisticRegression": (lr, ParamGridBuilder()
        .addGrid(lr.regParam, [0.01, 0.1])
        .addGrid(lr.elasticNetParam, [0.0, 0.5]).build()),
    "DecisionTree": (dt, ParamGridBuilder()
        .addGrid(dt.maxDepth, [5, 10])
        .addGrid(dt.maxBins, [32, 64]).build()),
    "RandomForest": (rf, ParamGridBuilder()
        .addGrid(rf.numTrees, [50, 100])
        .addGrid(rf.maxDepth, [8, 12]).build()),
    "GBT": (gbt, ParamGridBuilder()
        .addGrid(gbt.maxIter, [20, 50])
        .addGrid(gbt.maxDepth, [5, 8]).build()),
}

model_metrics = {}
fitted = {}
pred_cache = {}
for name, (est, grid) in grids.items():
    print(f"=== CV {name} ===")
    cv = CrossValidator(estimator=est, estimatorParamMaps=grid,
                        evaluator=auc_eval, numFolds=3, parallelism=4, seed=SEED)
    t0 = time.time()
    m = cv.fit(train)
    train_time = round(time.time() - t0, 1)
    best = m.bestModel
    pred = best.transform(test).cache(); pred.count()
    metrics = evaluate(pred)
    metrics["train_time_sec"] = train_time
    # capture best hyperparams
    bp = {}
    for p, v in best.extractParamMap().items():
        if p.name in ("regParam","elasticNetParam","maxDepth","maxBins","numTrees","maxIter"):
            bp[p.name] = v
    metrics["best_params"] = bp
    model_metrics[name] = metrics
    fitted[name] = best
    pred_cache[name] = pred
    print(name, metrics)

results["task3"] = {"model_metrics": model_metrics, "sample_rows": sampled_n,
                    "train_rows": train.count(), "test_rows": test.count(),
                    "feature_cols_categorical": cat_cols, "feature_cols_numeric": num_cols}

best_model_name = max(model_metrics, key=lambda k: model_metrics[k]["auc"])
results["task3"]["best_model"] = best_model_name
print("BEST:", best_model_name)

# model_metrics.csv
with open(f"{TAB}/model_metrics.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["model","accuracy","precision","recall","f1","auc","train_time_sec","best_params"])
    for n, mm in model_metrics.items():
        w.writerow([n, mm["accuracy"], mm["precision"], mm["recall"], mm["f1"],
                    mm["auc"], mm["train_time_sec"], json.dumps(mm["best_params"])])

# training_time + spark perf csvs (dashboard 4)
with open(f"{TAB}/training_time_statistics.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["model","train_time_sec","auc","f1"])
    for n, mm in model_metrics.items():
        w.writerow([n, mm["train_time_sec"], mm["auc"], mm["f1"]])

conf = dict(spark.sparkContext.getConf().getAll())
with open(f"{TAB}/spark_performance_metrics.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["metric","value"])
    rows = {
        "spark_version": spark.version,
        "master": conf.get("spark.master",""),
        "driver_memory": conf.get("spark.driver.memory",""),
        "shuffle_partitions": conf.get("spark.sql.shuffle.partitions",""),
        "default_parallelism": spark.sparkContext.defaultParallelism,
        "data_partitions": nparts,
        "total_rows": total_rows,
        "clean_rows": clean_n,
        "model_sample_rows": sampled_n,
    }
    for k,v in rows.items(): w.writerow([k,v])

# ============================ TASK 5: EVALUATION ============================
# build feature name list for importance
def feature_names():
    # Correct, robust source of truth: the assembled vector's ML metadata.
    meta = data.schema["features"].metadata.get("ml_attr", {})
    num_attrs = meta.get("num_attrs", 0)
    attrs = meta.get("attrs", {})
    names = [f"f{i}" for i in range(num_attrs)]
    for grp in attrs.values():
        for a in grp:
            idx = a["idx"]
            if idx >= len(names):
                names += [f"f{k}" for k in range(len(names), idx + 1)]
            names[idx] = a.get("name", f"f{idx}")
    # map StandardScaler outputs (num_scaled_i) back to original numeric names
    fixed = []
    for nm in names:
        if nm and nm.startswith("num_scaled_"):
            nm = num_cols[int(nm.split("_")[-1])]
        fixed.append(nm)
    return fixed

# Confusion matrices (subplot grid) + collect probs for ROC/PR
from pyspark.ml.functions import vector_to_array
fig_cm, axes = plt.subplots(2, 2, figsize=(10, 9))
roc_data = {}; pr_data = {}
from sklearn.metrics import roc_curve, precision_recall_curve, auc as sk_auc, confusion_matrix
for ax, name in zip(axes.ravel(), model_metrics.keys()):
    pred = pred_cache[name]
    pdf = (pred.withColumn("p1", vector_to_array("probability")[1])
               .select("label", "prediction", "p1").toPandas())
    cm = confusion_matrix(pdf["label"], pdf["prediction"])
    im = ax.imshow(cm, cmap="Blues")
    for (i,j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max()/2 else "black")
    ax.set_title(f"{name}\nacc={model_metrics[name]['accuracy']}")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["Short","Long"]); ax.set_yticklabels(["Short","Long"])
    fpr, tpr, _ = roc_curve(pdf["label"], pdf["p1"]); roc_data[name] = (fpr, tpr, sk_auc(fpr,tpr))
    prec, rec, _ = precision_recall_curve(pdf["label"], pdf["p1"]); pr_data[name] = (rec, prec, sk_auc(rec,prec))
fig_cm.suptitle("Confusion Matrices — NYC Taxi LongTrip Classification", fontsize=13)
fig_cm.tight_layout(); fig_cm.savefig(f"{FIG}/confusion_matrices.png", dpi=130); plt.close(fig_cm)

# combined ROC
plt.figure(figsize=(7,6))
for name,(fpr,tpr,a) in roc_data.items(): plt.plot(fpr,tpr,label=f"{name} (AUC={a:.3f})")
plt.plot([0,1],[0,1],"k--",alpha=.5); plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curves — Model Comparison"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIG}/roc_curves.png", dpi=130); plt.close()

# combined PR
plt.figure(figsize=(7,6))
for name,(rec,prec,a) in pr_data.items(): plt.plot(rec,prec,label=f"{name} (AUC={a:.3f})")
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall Curves — Model Comparison")
plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(f"{FIG}/pr_curves.png", dpi=130); plt.close()

# feature importance (best tree-based model; fall back to RF)
fnames = feature_names()
imp_model_name = best_model_name if best_model_name in ("RandomForest","GBT","DecisionTree") else "RandomForest"
imp_model = fitted[imp_model_name]
try:
    importances = imp_model.featureImportances.toArray()
except Exception:
    importances = np.abs(fitted["LogisticRegression"].coefficients.toArray()); imp_model_name="LogisticRegression"
n = min(len(fnames), len(importances))
pairs = sorted(zip(fnames[:n], importances[:n]), key=lambda x: -x[1])[:15]
plt.figure(figsize=(8,6))
labs = [p[0] for p in pairs][::-1]; vals=[p[1] for p in pairs][::-1]
plt.barh(labs, vals, color="#2b8cbe"); plt.title(f"Top 15 Feature Importances ({imp_model_name})")
plt.xlabel("Importance"); plt.tight_layout(); plt.savefig(f"{FIG}/feature_importance.png", dpi=130); plt.close()
with open(f"{TAB}/feature_importance.csv","w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["rank","feature","importance","model"])
    for r,(f_,v) in enumerate(pairs,1): w.writerow([r,f_,round(float(v),6),imp_model_name])
results["task5"] = {"importance_model": imp_model_name, "top_features": [(f_,round(float(v),6)) for f_,v in pairs],
                    "roc_auc": {k: round(v[2],4) for k,v in roc_data.items()},
                    "pr_auc": {k: round(v[2],4) for k,v in pr_data.items()}}

# ---- Stability analysis: drop 5% rows, retrain, compare ----
pert = sampled.sample(withReplacement=False, fraction=0.95, seed=SEED+7)
feat_model_p = feature_pipeline.fit(pert)
data_p = feat_model_p.transform(pert).select("features", F.col("LongTrip").alias("label")).cache()
tr_p, te_p = data_p.randomSplit([0.8,0.2], seed=SEED)
stability = {}
for name,(est,grid) in grids.items():
    # use best params found earlier (single fit, faster) by copying best model's params
    bm = fitted[name]
    est2 = est.copy()
    for p in ("regParam","elasticNetParam","maxDepth","maxBins","numTrees","maxIter"):
        try:
            est2 = est2.copy({est2.getParam(p): bm.getOrDefault(bm.getParam(p))})
        except Exception:
            pass
    mp = est2.fit(tr_p); pp = mp.transform(te_p)
    m2 = evaluate(pp)
    base = model_metrics[name]
    stability[name] = {
        "acc_base": base["accuracy"], "acc_pert": m2["accuracy"], "acc_delta": round(m2["accuracy"]-base["accuracy"],4),
        "f1_base": base["f1"], "f1_pert": m2["f1"], "f1_delta": round(m2["f1"]-base["f1"],4),
        "auc_base": base["auc"], "auc_pert": m2["auc"], "auc_delta": round(m2["auc"]-base["auc"],4),
    }
    print("stability", name, stability[name])
most_stable = min(stability, key=lambda k: abs(stability[k]["auc_delta"]))
least_stable = max(stability, key=lambda k: abs(stability[k]["auc_delta"]))
results["task5"]["stability"] = stability
results["task5"]["most_stable"] = most_stable
results["task5"]["least_stable"] = least_stable

# ============================ TASK 6: BUSINESS CSVs =========================
# hourly_trip_patterns.csv
(clean.groupBy("trip_hour")
    .agg(F.count("*").alias("trips"),
         F.round(F.avg("trip_duration"),2).alias("avg_duration_min"),
         F.round(F.avg("trip_distance"),2).alias("avg_distance_mi"),
         F.round(100*F.avg("LongTrip"),2).alias("long_trip_pct"))
    .orderBy("trip_hour").toPandas().to_csv(f"{TAB}/hourly_trip_patterns.csv", index=False))

# pickup_location_trends.csv (top 50 zones by volume)
(clean.groupBy("PULocationID")
    .agg(F.count("*").alias("trips"),
         F.round(F.avg("trip_duration"),2).alias("avg_duration_min"),
         F.round(100*F.avg("LongTrip"),2).alias("long_trip_pct"))
    .orderBy(F.desc("trips")).limit(50).toPandas()
    .to_csv(f"{TAB}/pickup_location_trends.csv", index=False))

# monthly_trip_statistics.csv
(clean.groupBy("trip_month")
    .agg(F.count("*").alias("trips"),
         F.round(F.avg("trip_duration"),2).alias("avg_duration_min"),
         F.round(F.avg("trip_distance"),2).alias("avg_distance_mi"),
         F.round(F.avg("total_amount"),2).alias("avg_total_fare"),
         F.round(100*F.avg("LongTrip"),2).alias("long_trip_pct"))
    .orderBy("trip_month").toPandas().to_csv(f"{TAB}/monthly_trip_statistics.csv", index=False))

# ============================ SAVE RESULTS ==================================
with open(f"{BASE}/output/results.json", "w") as fh:
    json.dump(results, fh, indent=2, default=str)
print("ALL DONE -> output/results.json")
spark.stop()
