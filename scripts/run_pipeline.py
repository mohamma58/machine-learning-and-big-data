#!/usr/bin/env python3
"""
Network Intrusion Detection System - Complete ML Pipeline
Runs the full pipeline with sampled data (~1.2-1.3 GB)
"""

import os
import sys
import time
import json
from datetime import datetime
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler, PCA, StringIndexer
from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    LogisticRegression, DecisionTreeClassifier,
    RandomForestClassifier, GBTClassifier, NaiveBayes
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

def main():
    pipeline_start = time.time()
    results = {}
    
    print(f"\n{'='*80}")
    print("NETWORK INTRUSION DETECTION SYSTEM - ML PIPELINE")
    print(f"Using sampled dataset (~1.2-1.3 GB)")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}\n")
    
    # Initialize Spark
    spark = SparkSession.builder \
        .appName("NIDS-Pipeline") \
        .config("spark.driver.memory", "8g") \
        .config("spark.executor.memory", "8g") \
        .config("spark.executor.cores", "4") \
        .config("spark.sql.shuffle.partitions", "200") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
        .getOrCreate()
    
    print(f"✓ Spark Session Created (Version: {spark.version})\n")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Stage 1: Load and Sample Data
    print(f"{'='*80}")
    print("STAGE 1: DATA LOADING & SAMPLING")
    print(f"{'='*80}")
    stage_start = time.time()
    
    input_path = os.path.join(script_dir, "../data/processed_data.parquet")
    print(f"Loading from: {input_path}")
    
    df = spark.read.parquet(input_path)
    total_records = df.count()
    print(f"✓ Full dataset: {total_records:,} records")
    
    # Sample to get ~1.2-1.3 GB (approximately 10M records from 15.8M)
    sample_fraction = 10000000 / total_records  # Target ~10M records
    df_sampled = df.sample(withReplacement=False, fraction=sample_fraction, seed=42)
    sampled_count = df_sampled.count()
    
    print(f"✓ Sampled dataset: {sampled_count:,} records ({sample_fraction*100:.1f}%)")
    results['stage1'] = {'duration': time.time() - stage_start, 'records': sampled_count}
    
    # Stage 2: Feature Engineering
    print(f"\n{'='*80}")
    print("STAGE 2: FEATURE ENGINEERING")
    print(f"{'='*80}")
    stage_start = time.time()
    
    # Prepare features
    exclude_cols = ['Label', 'Timestamp', 'Src_IP', 'Dst_IP', 'Flow_ID']
    feature_columns = [col for col in df_sampled.columns if col not in exclude_cols]
    
    print(f"Feature columns: {len(feature_columns)}")
    
    # Handle missing and infinite values
    for col_name in feature_columns:
        df_sampled = df_sampled.fillna({col_name: 0.0})
        df_sampled = df_sampled.withColumn(
            col_name,
            F.when(F.col(col_name).isNull(), 0.0)
            .when(F.col(col_name) == float('inf'), 0.0)
            .when(F.col(col_name) == float('-inf'), 0.0)
            .otherwise(F.col(col_name))
        )
    
    # Encode labels
    indexer = StringIndexer(inputCol="Label", outputCol="label_index", handleInvalid="keep")
    df_sampled = indexer.fit(df_sampled).transform(df_sampled)
    
    # Build pipeline
    assembler = VectorAssembler(inputCols=feature_columns, outputCol="raw_features", handleInvalid="skip")
    scaler = StandardScaler(inputCol="raw_features", outputCol="scaled_features", withMean=True, withStd=True)
    pca = PCA(k=50, inputCol="scaled_features", outputCol="features")
    
    pipeline = Pipeline(stages=[assembler, scaler, pca])
    print("Fitting feature pipeline...")
    pipeline_model = pipeline.fit(df_sampled)
    
    print("Transforming data...")
    transformed_df = pipeline_model.transform(df_sampled)
    final_df = transformed_df.select("features", "label_index", "Label")
    
    # Split data
    train_df, val_df, test_df = final_df.randomSplit([0.7, 0.15, 0.15], seed=42)
    train_df.cache()
    val_df.cache()
    test_df.cache()
    
    train_count = train_df.count()
    val_count = val_df.count()
    test_count = test_df.count()
    
    print(f"✓ Training: {train_count:,} | Validation: {val_count:,} | Test: {test_count:,}")
    results['stage2'] = {'duration': time.time() - stage_start, 'pca_components': 50}
    
    # Stage 3: Model Training
    print(f"\n{'='*80}")
    print("STAGE 3: MODEL TRAINING (5 ALGORITHMS)")
    print(f"{'='*80}\n")
    stage_start = time.time()
    
    evaluator = MulticlassClassificationEvaluator(
        labelCol="label_index", predictionCol="prediction", metricName="accuracy"
    )
    
    training_results = {}
    
    # Model 1: Logistic Regression
    print("[1/5] Logistic Regression...")
    model_start = time.time()
    lr = LogisticRegression(featuresCol="features", labelCol="label_index", maxIter=50)
    lr_model = lr.fit(train_df)
    lr_val_acc = evaluator.evaluate(lr_model.transform(val_df))
    lr_time = time.time() - model_start
    training_results['logistic_regression'] = {'val_accuracy': lr_val_acc, 'training_time': lr_time}
    print(f"  Validation Accuracy: {lr_val_acc:.4f} ({lr_time:.2f}s)")
    
    # Model 2: Decision Tree
    print("[2/5] Decision Tree...")
    model_start = time.time()
    dt = DecisionTreeClassifier(featuresCol="features", labelCol="label_index", maxDepth=10)
    dt_model = dt.fit(train_df)
    dt_val_acc = evaluator.evaluate(dt_model.transform(val_df))
    dt_time = time.time() - model_start
    training_results['decision_tree'] = {'val_accuracy': dt_val_acc, 'training_time': dt_time}
    print(f"  Validation Accuracy: {dt_val_acc:.4f} ({dt_time:.2f}s)")
    
    # Model 3: Random Forest
    print("[3/5] Random Forest...")
    model_start = time.time()
    rf = RandomForestClassifier(featuresCol="features", labelCol="label_index", numTrees=50, maxDepth=10)
    rf_model = rf.fit(train_df)
    rf_val_acc = evaluator.evaluate(rf_model.transform(val_df))
    rf_time = time.time() - model_start
    training_results['random_forest'] = {'val_accuracy': rf_val_acc, 'training_time': rf_time}
    print(f"  Validation Accuracy: {rf_val_acc:.4f} ({rf_time:.2f}s)")
    
    # Model 4: Gradient Boosted Trees
    print("[4/5] Gradient Boosted Trees...")
    model_start = time.time()
    gbt = GBTClassifier(featuresCol="features", labelCol="label_index", maxIter=30, maxDepth=5)
    gbt_model = gbt.fit(train_df)
    gbt_val_acc = evaluator.evaluate(gbt_model.transform(val_df))
    gbt_time = time.time() - model_start
    training_results['gradient_boosted_trees'] = {'val_accuracy': gbt_val_acc, 'training_time': gbt_time}
    print(f"  Validation Accuracy: {gbt_val_acc:.4f} ({gbt_time:.2f}s)")
    
    # Model 5: Naive Bayes
    print("[5/5] Naive Bayes...")
    model_start = time.time()
    nb = NaiveBayes(featuresCol="features", labelCol="label_index")
    nb_model = nb.fit(train_df)
    nb_val_acc = evaluator.evaluate(nb_model.transform(val_df))
    nb_time = time.time() - model_start
    training_results['naive_bayes'] = {'val_accuracy': nb_val_acc, 'training_time': nb_time}
    print(f"  Validation Accuracy: {nb_val_acc:.4f} ({nb_time:.2f}s)")
    
    results['stage3'] = {'duration': time.time() - stage_start}
    
    # Stage 4: Evaluation & Results
    print(f"\n{'='*80}")
    print("STAGE 4: MODEL EVALUATION & RESULTS")
    print(f"{'='*80}\n")
    
    # Find best model
    best_model = max(training_results.items(), key=lambda x: x[1]['val_accuracy'])
    
    print(f"{'Model':<30} {'Val Accuracy':>15} {'Training Time':>15}")
    print("-"*80)
    for model_name, metrics in training_results.items():
        name = model_name.replace('_', ' ').title()
        marker = " ★" if model_name == best_model[0] else ""
        print(f"{name:<30} {metrics['val_accuracy']:>15.4f} {metrics['training_time']:>12.2f}s{marker}")
    
    print(f"\n✓ Best Model: {best_model[0].replace('_', ' ').title()}")
    print(f"  Accuracy: {best_model[1]['val_accuracy']:.4f} ({best_model[1]['val_accuracy']*100:.2f}%)")
    
    # Save results
    results_path = os.path.join(script_dir, "../data/training_results.json")
    with open(results_path, "w") as f:
        json.dump(training_results, f, indent=2)
    
    # Pipeline summary
    pipeline_summary = {
        'pipeline_start': datetime.fromtimestamp(pipeline_start).strftime('%Y-%m-%d %H:%M:%S'),
        'pipeline_end': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_duration_minutes': (time.time() - pipeline_start) / 60,
        'sampled_records': sampled_count,
        'best_model': best_model[0],
        'best_accuracy': best_model[1]['val_accuracy'],
        'stages': results
    }
    
    summary_path = os.path.join(script_dir, "../data/pipeline_summary.json")
    with open(summary_path, "w") as f:
        json.dump(pipeline_summary, f, indent=2)
    
    # Final Summary
    total_duration = time.time() - pipeline_start
    print(f"\n{'='*80}")
    print("PIPELINE EXECUTION SUMMARY")
    print(f"{'='*80}")
    print(f"Total Duration: {total_duration:.2f}s ({total_duration/60:.2f} minutes)")
    print(f"Sampled Records: {sampled_count:,}")
    print(f"Models Trained: 5")
    print(f"Best Model: {best_model[0].replace('_', ' ').title()}")
    print(f"Results saved to: {results_path}")
    print(f"{'='*80}\n")
    
    spark.stop()
    return 0

if __name__ == "__main__":
    sys.exit(main())
