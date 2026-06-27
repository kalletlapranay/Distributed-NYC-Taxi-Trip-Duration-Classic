"""
Quick patch: recompute feature importance with CORRECT feature names.
Reproduces the same stratified sample (same seed/fraction) and retrains a single
GBT with the best hyperparameters found by CV (maxDepth=5, maxBins=32, maxIter=50),
then rewrites feature_importance.csv / .png and patches results.json task5.top_features.
"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import GBTClassifier

BASE = "/Users/intern1/Desktop/VK"
FIG, TAB = f"{BASE}/output/figures", f"{BASE}/output/tableau"
SEED = 42
CLEAN_N = 17648563          # from the full run
FRAC = 60000 / CLEAN_N      # reproduces the exact same sampleBy

spark = (SparkSession.builder.appName("patch_importance")
         .master("local[6]").config("spark.driver.memory","8g")
         .config("spark.sql.shuffle.partitions","24")
         .config("spark.ui.showConsoleProgress","false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet(f"{BASE}/nyctaxidata/yellow_tripdata_2025-*.parquet").dropDuplicates()
df = df.withColumn("trip_duration",
        (F.col("tpep_dropoff_datetime").cast("timestamp").cast("long")
         - F.col("tpep_pickup_datetime").cast("timestamp").cast("long"))/60.0)
key = ["VendorID","RatecodeID","payment_type","PULocationID","DOLocationID",
       "passenger_count","trip_distance","tpep_pickup_datetime","tpep_dropoff_datetime"]
clean = (df.dropna(subset=key)
    .filter((F.col("trip_duration")>=1)&(F.col("trip_duration")<=300))
    .filter((F.col("trip_distance")>0)&(F.col("trip_distance")<=100))
    .filter((F.col("passenger_count")>=1)&(F.col("passenger_count")<=6))
    .filter((F.col("PULocationID")>=1)&(F.col("PULocationID")<=265))
    .filter((F.col("DOLocationID")>=1)&(F.col("DOLocationID")<=265))
    .filter(F.col("fare_amount")>=0)
    .withColumn("LongTrip",(F.col("trip_duration")>30).cast("int"))
    .withColumn("trip_hour",F.hour("tpep_pickup_datetime"))
    .withColumn("trip_day",F.dayofmonth("tpep_pickup_datetime"))
    .withColumn("trip_month",F.month("tpep_pickup_datetime"))
    .withColumn("pickup_weekday",F.dayofweek("tpep_pickup_datetime"))
    .withColumn("average_speed",F.col("trip_distance")/(F.col("trip_duration")/60.0)))
clean = clean.filter((F.col("average_speed")>0)&(F.col("average_speed")<=100))

sampled = clean.sampleBy("LongTrip", fractions={0:FRAC,1:FRAC}, seed=SEED)

cat_cols = ["VendorID","RatecodeID","payment_type","PULocationID","DOLocationID"]
num_cols = ["trip_distance","trip_hour","trip_day","trip_month","pickup_weekday","passenger_count"]
stages = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in cat_cols]
stages += [OneHotEncoder(inputCols=[f"{c}_idx" for c in cat_cols],
                         outputCols=[f"{c}_oh" for c in cat_cols], handleInvalid="keep"),
           VectorAssembler(inputCols=num_cols, outputCol="num_vec"),
           StandardScaler(inputCol="num_vec", outputCol="num_scaled", withMean=True, withStd=True),
           VectorAssembler(inputCols=[f"{c}_oh" for c in cat_cols]+["num_scaled"], outputCol="features")]
feat_model = Pipeline(stages=stages).fit(sampled)
data = feat_model.transform(sampled).select("features", F.col("LongTrip").alias("label")).cache()
train, _ = data.randomSplit([0.8,0.2], seed=SEED)

def feature_names():
    meta = data.schema["features"].metadata.get("ml_attr", {})
    n = meta.get("num_attrs",0); attrs = meta.get("attrs",{})
    names = [f"f{i}" for i in range(n)]
    for grp in attrs.values():
        for a in grp:
            i = a["idx"]
            if i >= len(names): names += [f"f{k}" for k in range(len(names), i+1)]
            names[i] = a.get("name", f"f{i}")
    return [num_cols[int(x.split("_")[-1])] if x.startswith("num_scaled_") else x for x in names]

print("training GBT (best params)...")
gbt = GBTClassifier(featuresCol="features", labelCol="label",
                    maxDepth=5, maxBins=32, maxIter=50, seed=SEED).fit(train)
imp = gbt.featureImportances.toArray()
fnames = feature_names()
n = min(len(fnames), len(imp))
pairs = sorted(zip(fnames[:n], imp[:n]), key=lambda x:-x[1])[:15]
print("TOP 15:")
for r,(f_,v) in enumerate(pairs,1): print(f"{r:2d}. {f_:<22} {v:.5f}")

# rewrite CSV
import csv
with open(f"{TAB}/feature_importance.csv","w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["rank","feature","importance","model"])
    for r,(f_,v) in enumerate(pairs,1): w.writerow([r,f_,round(float(v),6),"GBT"])
# rewrite figure
plt.figure(figsize=(8,6))
labs=[p[0] for p in pairs][::-1]; vals=[p[1] for p in pairs][::-1]
plt.barh(labs, vals, color="#2b8cbe"); plt.title("Top 15 Feature Importances (GBT)")
plt.xlabel("Importance"); plt.tight_layout(); plt.savefig(f"{FIG}/feature_importance.png", dpi=130); plt.close()
# patch results.json
with open(f"{BASE}/output/results.json") as fh: res=json.load(fh)
res.setdefault("task5",{})["top_features"]=[(f_,round(float(v),6)) for f_,v in pairs]
res["task5"]["importance_model"]="GBT"
with open(f"{BASE}/output/results.json","w") as fh: json.dump(res,fh,indent=2,default=str)
print("PATCHED feature_importance.csv/.png and results.json")
spark.stop()
