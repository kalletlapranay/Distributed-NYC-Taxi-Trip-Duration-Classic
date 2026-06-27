Generate a complete PySpark machine learning project using the NYC Taxi Trip Records dataset.

Project Title

Distributed NYC Taxi Trip Duration Classification Using PySpark and NYC Taxi Trip Records

Dataset

NYC Taxi & Limousine Commission (TLC) Trip Records

Dataset files may be stored as CSV or Parquet.

Example file:

DATA_PATH = "data/yellow_tripdata_2024-01.parquet"

The solution must automatically work whether the dataset is CSV or Parquet.

Business Problem

The objective is to predict whether a taxi journey will be classified as a long trip or a short trip before completion.

Create a binary target variable:

LongTrip = 1 if trip_duration > 30 minutes
LongTrip = 0 otherwise

This is a supervised binary classification problem.

The project should focus on helping transportation operators understand trip patterns, travel demand, and factors contributing to longer journey durations.

Big Data Requirements

Demonstrate and explain:

Volume
Velocity
Variety
Veracity
Value

Provide notebook markdown and report-ready explanations for each dimension.

Task 1 Requirements — Data Understanding

Generate code and markdown for:

Dataset Overview

Display:

df.show(20)
df.printSchema()
df.count()
len(df.columns)

Calculate:

File size
Row count
Column count
Dataset storage format
Number of Spark partitions

Provide report-ready text for:

Problem Definition

Explain:

Real-world transportation problem
Why prediction is important
Why classification was selected
Dataset Description

Include:

Dataset source
Dataset characteristics
Data structure
File size
Row count
Column count
Five Vs Table

Create a complete table suitable for direct insertion into an answer sheet.

Ethical and Licensing Considerations

Discuss:

Public transportation data
Passenger privacy
Data quality
Fairness considerations
Task 2 Requirements — Data Engineering

Perform:

Data Cleaning

Remove:

Duplicate records
Invalid coordinates
Null values

Filter unrealistic journeys.

Feature Engineering

Create:

trip_duration
trip_hour
trip_day
trip_month
pickup_weekday
trip_distance
average_speed

Create categorical features:

VendorID
RatecodeID
payment_type
PULocationID
DOLocationID
Feature Processing

Use:

StringIndexer
OneHotEncoder
VectorAssembler
StandardScaler
Pipeline

Build a reusable PySpark ML Pipeline.

Provide:

Data preprocessing explanation
Feature engineering table
Pipeline description
Screenshot guidance
Task 3 Requirements — Model Development

Train and compare:

Model 1

Logistic Regression

Hyperparameter tuning:

regParam = [0.01, 0.1]
elasticNetParam = [0.0, 0.5]
Model 2

Decision Tree

Hyperparameter tuning:

maxDepth = [5, 10]
maxBins = [32, 64]
Model 3

Random Forest

Hyperparameter tuning:

numTrees = [50, 100]
maxDepth = [8, 12]
Model 4

GBTClassifier

Hyperparameter tuning:

maxIter = [20, 50]
maxDepth = [5, 8]

Use:

CrossValidator
ParamGridBuilder
3-fold validation

Record:

Training time
Accuracy
Precision
Recall
F1-score
AUC-ROC

Create a final model comparison table.

Identify the best-performing model.

Provide answer-sheet-ready explanations for each algorithm and model justification.

Task 4 Requirements — Distributed Computing

Demonstrate:

Caching
clean_df.cache()
Persistence
from pyspark import StorageLevel

clean_df.persist(StorageLevel.MEMORY_AND_DISK)
Repartitioning
clean_df = clean_df.repartition(200)

Display:

clean_df.rdd.getNumPartitions()

Display Spark configuration:

spark.sparkContext.getConf().getAll()

Measure:

Number of partitions
Jobs
Stages
Executor memory
Driver memory
Number of cores

Provide:

Spark UI interpretation
Resource configuration explanation
Distributed processing discussion
Task 5 Requirements — Evaluation and Stability

Generate:

Confusion Matrices

For all four models.

ROC Curves

Combined comparison chart.

Precision–Recall Curves

Combined comparison chart.

Feature Importance

Use:

featureImportances

Display top 15 features.

Stability Analysis

Create a perturbed dataset by:

Removing 5% of rows

or

Adding small random noise

Retrain using sampled data.

Compare:

Accuracy changes
F1 changes
AUC changes

Identify:

Most stable model
Least stable model

Provide answer-sheet-ready discussion.

Task 6 Requirements — Tableau Export

Export CSV files:

Dashboard 1

Data Quality & Pipeline Monitoring

data_quality_summary.csv
Dashboard 2

Model Performance & Feature Importance

model_metrics.csv
feature_importance.csv
Dashboard 3

Business Insights

hourly_trip_patterns.csv
pickup_location_trends.csv
monthly_trip_statistics.csv
Dashboard 4

Scalability & Cost Analysis

training_time_statistics.csv
spark_performance_metrics.csv

Provide dashboard narratives suitable for direct insertion into an answer sheet.

Notebook Structure

Create six notebooks:

Task1_Data_Understanding.ipynb
Task2_Data_Engineering.ipynb
Task3_Model_Development.ipynb
Task4_Distributed_Computing.ipynb
Task5_Evaluation_and_Stability.ipynb
Task6_Tableau_Export.ipynb

For every notebook include:

Objective
Methodology
Code
Output
Interpretation
Screenshot checklist
Report-ready write-up
Performance Optimisation

Assume execution on:

Windows 11
AMD Ryzen 5 5500H
8 GB RAM

Use memory-efficient Spark settings.

Perform EDA on the full dataset.

Use stratified sampling for model training when required.

Optimise for local execution and minimise unnecessary shuffles.

Final Deliverables

Generate:

Complete executable PySpark code.
Academic markdown explanations.
Output tables.
Evaluation metrics.
Visualisation code.
Tableau export files.
Text that can be copied directly into an assignment answer sheet.
Figure captions and screenshot guidance for every section.

Do not provide generic examples. Use NYC Taxi Trip Duration Classification throughout the entire project and ensure all outputs, variables, explanations, and visualisations are specific to this transportation analytics problem.