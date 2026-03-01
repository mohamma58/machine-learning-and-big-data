"""
Test Suite for Network Intrusion Detection System Pipeline
Tests data ingestion, feature engineering, model training, and evaluation components.
"""

import pytest
import os
import sys
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, isnan, when
from pyspark.ml.classification import (
    LogisticRegressionModel,
    DecisionTreeClassificationModel,
    RandomForestClassificationModel,
    MultilayerPerceptronClassificationModel
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
import json


# Test Configuration
TEST_DATA_PATH = "../data/test_data_sampled.parquet"
TRAIN_DATA_PATH = "../data/train_data_sampled.parquet"
VAL_DATA_PATH = "../data/val_data_sampled.parquet"
MODEL_PATH_PREFIX = "../data/models/"
RESULTS_PATH = "../data/model_results.json"


@pytest.fixture(scope="session")
def spark():
    """Create a Spark session for testing."""
    spark = SparkSession.builder \
        .appName("NIDS-Testing") \
        .config("spark.driver.memory", "4g") \
        .config("spark.executor.memory", "4g") \
        .config("spark.sql.shuffle.partitions", "50") \
        .config("spark.sql.adaptive.enabled", "true") \
        .getOrCreate()
    
    yield spark
    
    spark.stop()


@pytest.fixture(scope="session")
def test_data(spark):
    """Load test dataset."""
    if not os.path.exists(TEST_DATA_PATH):
        pytest.skip(f"Test data not found at {TEST_DATA_PATH}")
    
    df = spark.read.parquet(TEST_DATA_PATH)
    return df


@pytest.fixture(scope="session")
def train_data(spark):
    """Load training dataset."""
    if not os.path.exists(TRAIN_DATA_PATH):
        pytest.skip(f"Training data not found at {TRAIN_DATA_PATH}")
    
    df = spark.read.parquet(TRAIN_DATA_PATH)
    return df


@pytest.fixture(scope="session")
def val_data(spark):
    """Load validation dataset."""
    if not os.path.exists(VAL_DATA_PATH):
        pytest.skip(f"Validation data not found at {VAL_DATA_PATH}")
    
    df = spark.read.parquet(VAL_DATA_PATH)
    return df


# ============================================================================
# DATA INGESTION TESTS
# ============================================================================

class TestDataIngestion:
    """Test suite for data ingestion and preprocessing."""
    
    def test_data_files_exist(self):
        """Test that required data files exist."""
        assert os.path.exists(TRAIN_DATA_PATH), "Training data file not found"
        assert os.path.exists(VAL_DATA_PATH), "Validation data file not found"
        assert os.path.exists(TEST_DATA_PATH), "Test data file not found"
    
    def test_data_not_empty(self, train_data, val_data, test_data):
        """Test that datasets are not empty."""
        assert train_data.count() > 0, "Training data is empty"
        assert val_data.count() > 0, "Validation data is empty"
        assert test_data.count() > 0, "Test data is empty"
    
    def test_data_schema(self, train_data):
        """Test that required columns exist in the dataset."""
        required_columns = ['features', 'label_index', 'Label']
        columns = train_data.columns
        
        for col_name in required_columns:
            assert col_name in columns, f"Required column '{col_name}' not found"
    
    def test_data_split_proportions(self, train_data, val_data, test_data):
        """Test that data split proportions are approximately correct."""
        train_count = train_data.count()
        val_count = val_data.count()
        test_count = test_data.count()
        total = train_count + val_count + test_count
        
        train_ratio = train_count / total
        val_ratio = val_count / total
        test_ratio = test_count / total
        
        # Allow 5% tolerance
        assert 0.65 <= train_ratio <= 0.75, f"Train ratio {train_ratio:.2%} not in expected range"
        assert 0.10 <= val_ratio <= 0.20, f"Val ratio {val_ratio:.2%} not in expected range"
        assert 0.10 <= test_ratio <= 0.20, f"Test ratio {test_ratio:.2%} not in expected range"
    
    def test_no_null_labels(self, train_data, val_data, test_data):
        """Test that there are no null labels."""
        assert train_data.filter(col("label_index").isNull()).count() == 0, "Null labels in training data"
        assert val_data.filter(col("label_index").isNull()).count() == 0, "Null labels in validation data"
        assert test_data.filter(col("label_index").isNull()).count() == 0, "Null labels in test data"
    
    def test_label_values(self, train_data):
        """Test that label values are within expected range."""
        max_label = train_data.agg({"label_index": "max"}).collect()[0][0]
        min_label = train_data.agg({"label_index": "min"}).collect()[0][0]
        
        assert min_label >= 0, "Label values should be non-negative"
        assert max_label < 20, "Label values should be less than 20"


# ============================================================================
# FEATURE ENGINEERING TESTS
# ============================================================================

class TestFeatureEngineering:
    """Test suite for feature engineering."""
    
    def test_feature_vector_exists(self, train_data):
        """Test that feature vectors exist."""
        assert 'features' in train_data.columns, "Features column not found"
        
        sample = train_data.select("features").first()
        assert sample is not None, "Features are null"
        assert sample['features'] is not None, "Feature vector is null"
    
    def test_feature_vector_size(self, train_data):
        """Test that feature vectors have expected size."""
        sample = train_data.select("features").first()
        feature_size = len(sample['features'])
        
        # Expected: 84 original + 6 engineered = 88 features (or close to it)
        assert 80 <= feature_size <= 100, f"Feature vector size {feature_size} not in expected range"
    
    def test_no_nan_in_features(self, train_data):
        """Test that feature vectors don't contain NaN values."""
        from pyspark.ml.linalg import VectorUDT
        from pyspark.sql.functions import udf
        import numpy as np
        
        @udf(returnType="boolean")
        def has_nan(vector):
            if vector is None:
                return True
            arr = vector.toArray()
            return bool(np.isnan(arr).any())
        
        nan_count = train_data.filter(has_nan(col("features"))).count()
        assert nan_count == 0, f"Found {nan_count} rows with NaN in feature vectors"
    
    def test_string_indexer(self, train_data):
        """Test that labels are properly indexed."""
        distinct_labels = train_data.select("label_index").distinct().count()
        
        assert distinct_labels > 1, "Only one class found - indexing may have failed"
        assert distinct_labels <= 20, "Too many classes - indexing may have failed"


# ============================================================================
# MODEL TRAINING TESTS
# ============================================================================

class TestModelTraining:
    """Test suite for model training."""
    
    def test_model_files_exist(self):
        """Test that trained model files exist."""
        models = [
            "logistic_regression_model",
            "decision_tree_model",
            "random_forest_model",
            "mlp_model"
        ]
        
        for model_name in models:
            model_path = os.path.join(MODEL_PATH_PREFIX, model_name)
            assert os.path.exists(model_path), f"Model {model_name} not found at {model_path}"
    
    def test_models_loadable(self, spark):
        """Test that models can be loaded successfully."""
        lr_model = LogisticRegressionModel.load(f"{MODEL_PATH_PREFIX}/logistic_regression_model")
        assert lr_model is not None, "Logistic Regression model failed to load"
        
        dt_model = DecisionTreeClassificationModel.load(f"{MODEL_PATH_PREFIX}/decision_tree_model")
        assert dt_model is not None, "Decision Tree model failed to load"
        
        rf_model = RandomForestClassificationModel.load(f"{MODEL_PATH_PREFIX}/random_forest_model")
        assert rf_model is not None, "Random Forest model failed to load"
        
        mlp_model = MultilayerPerceptronClassificationModel.load(f"{MODEL_PATH_PREFIX}/mlp_model")
        assert mlp_model is not None, "MLP model failed to load"
    
    def test_model_results_file(self):
        """Test that model results JSON file exists and is valid."""
        assert os.path.exists(RESULTS_PATH), f"Results file not found at {RESULTS_PATH}"
        
        with open(RESULTS_PATH, 'r') as f:
            results = json.load(f)
        
        assert len(results) >= 4, "Should have at least 4 model results"
        
        # Check that each model has required metrics
        for model_name, metrics in results.items():
            assert 'val_accuracy' in metrics, f"{model_name} missing val_accuracy"
            assert 'val_f1' in metrics, f"{model_name} missing val_f1"
            assert 'training_time' in metrics, f"{model_name} missing training_time"
    
    def test_random_forest_parameters(self, spark):
        """Test Random Forest model parameters."""
        rf_model = RandomForestClassificationModel.load(f"{MODEL_PATH_PREFIX}/random_forest_model")
        
        num_trees = rf_model.getNumTrees
        assert num_trees >= 10, f"Random Forest should have at least 10 trees, got {num_trees}"
        assert num_trees <= 100, f"Random Forest should have at most 100 trees, got {num_trees}"
    
    def test_mlp_architecture(self, spark):
        """Test MLP model architecture."""
        mlp_model = MultilayerPerceptronClassificationModel.load(f"{MODEL_PATH_PREFIX}/mlp_model")
        
        layers = mlp_model.layers
        assert len(layers) >= 3, "MLP should have at least 3 layers (input, hidden, output)"
        assert layers[0] > 50, "Input layer should have more than 50 features"
        assert layers[-1] > 1, "Output layer should have more than 1 class"


# ============================================================================
# MODEL EVALUATION TESTS
# ============================================================================

class TestModelEvaluation:
    """Test suite for model evaluation."""
    
    def test_model_predictions(self, spark, test_data):
        """Test that models can make predictions on test data."""
        models = {
            "lr": LogisticRegressionModel.load(f"{MODEL_PATH_PREFIX}/logistic_regression_model"),
            "dt": DecisionTreeClassificationModel.load(f"{MODEL_PATH_PREFIX}/decision_tree_model"),
            "rf": RandomForestClassificationModel.load(f"{MODEL_PATH_PREFIX}/random_forest_model"),
            "mlp": MultilayerPerceptronClassificationModel.load(f"{MODEL_PATH_PREFIX}/mlp_model")
        }
        
        test_sample = test_data.limit(100)
        
        for model_name, model in models.items():
            predictions = model.transform(test_sample)
            assert 'prediction' in predictions.columns, f"{model_name} predictions missing prediction column"
            assert predictions.filter(col("prediction").isNull()).count() == 0, f"{model_name} has null predictions"
    
    def test_model_accuracy_threshold(self, spark, test_data):
        """Test that models meet minimum accuracy threshold."""
        models = {
            "Logistic Regression": LogisticRegressionModel.load(f"{MODEL_PATH_PREFIX}/logistic_regression_model"),
            "Decision Tree": DecisionTreeClassificationModel.load(f"{MODEL_PATH_PREFIX}/decision_tree_model"),
            "Random Forest": RandomForestClassificationModel.load(f"{MODEL_PATH_PREFIX}/random_forest_model")
        }
        
        evaluator = MulticlassClassificationEvaluator(
            labelCol="label_index",
            predictionCol="prediction",
            metricName="accuracy"
        )
        
        test_sample = test_data.limit(1000)
        min_accuracy = 0.80  # 80% minimum
        
        for model_name, model in models.items():
            predictions = model.transform(test_sample)
            accuracy = evaluator.evaluate(predictions)
            assert accuracy >= min_accuracy, f"{model_name} accuracy {accuracy:.2%} below threshold {min_accuracy:.2%}"
    
    def test_prediction_distribution(self, spark, test_data):
        """Test that predictions are distributed across multiple classes."""
        dt_model = DecisionTreeClassificationModel.load(f"{MODEL_PATH_PREFIX}/decision_tree_model")
        
        test_sample = test_data.limit(1000)
        predictions = dt_model.transform(test_sample)
        
        distinct_predictions = predictions.select("prediction").distinct().count()
        assert distinct_predictions > 1, "Model only predicting one class"
    
    def test_confusion_matrix_generation(self, spark, test_data):
        """Test that confusion matrix can be generated."""
        from pyspark.mllib.evaluation import MulticlassMetrics
        
        dt_model = DecisionTreeClassificationModel.load(f"{MODEL_PATH_PREFIX}/decision_tree_model")
        
        test_sample = test_data.limit(500)
        predictions = dt_model.transform(test_sample)
        
        pred_and_labels = predictions.select(['prediction', 'label_index']).rdd
        metrics = MulticlassMetrics(pred_and_labels.map(lambda x: (float(x[0]), float(x[1]))))
        
        cm = metrics.confusionMatrix().toArray()
        assert cm.shape[0] > 1, "Confusion matrix should have more than 1 class"
        assert cm.sum() > 0, "Confusion matrix is empty"


# ============================================================================
# INTEGRATION TESTS
# ============================================================================

class TestPipelineIntegration:
    """Integration tests for the complete pipeline."""
    
    def test_end_to_end_prediction(self, spark, test_data):
        """Test end-to-end prediction pipeline."""
        # Load best model
        dt_model = DecisionTreeClassificationModel.load(f"{MODEL_PATH_PREFIX}/decision_tree_model")
        
        # Get a sample
        test_sample = test_data.limit(10)
        
        # Make predictions
        predictions = dt_model.transform(test_sample)
        
        # Verify output schema
        required_columns = ['features', 'label_index', 'prediction', 'rawPrediction', 'probability']
        for col_name in required_columns:
            assert col_name in predictions.columns, f"Missing column {col_name} in predictions"
        
        # Verify predictions are valid
        pred_count = predictions.count()
        assert pred_count == 10, f"Expected 10 predictions, got {pred_count}"
    
    def test_model_consistency(self, spark, test_data):
        """Test that model predictions are consistent."""
        dt_model = DecisionTreeClassificationModel.load(f"{MODEL_PATH_PREFIX}/decision_tree_model")
        
        test_sample = test_data.limit(100).cache()
        
        # Make predictions twice
        predictions1 = dt_model.transform(test_sample).select("prediction").collect()
        predictions2 = dt_model.transform(test_sample).select("prediction").collect()
        
        # Compare
        for p1, p2 in zip(predictions1, predictions2):
            assert p1['prediction'] == p2['prediction'], "Predictions are not consistent"
    
    def test_all_models_voting(self, spark, test_data):
        """Test ensemble voting from all models."""
        models = {
            "lr": LogisticRegressionModel.load(f"{MODEL_PATH_PREFIX}/logistic_regression_model"),
            "dt": DecisionTreeClassificationModel.load(f"{MODEL_PATH_PREFIX}/decision_tree_model"),
            "rf": RandomForestClassificationModel.load(f"{MODEL_PATH_PREFIX}/random_forest_model"),
            "mlp": MultilayerPerceptronClassificationModel.load(f"{MODEL_PATH_PREFIX}/mlp_model")
        }
        
        test_sample = test_data.limit(10)
        
        all_predictions = []
        for model_name, model in models.items():
            preds = model.transform(test_sample).select("prediction").collect()
            all_predictions.append([p['prediction'] for p in preds])
        
        # Verify all models produced predictions
        assert len(all_predictions) == 4, "Should have predictions from 4 models"
        
        for preds in all_predictions:
            assert len(preds) == 10, "Each model should produce 10 predictions"


# ============================================================================
# PERFORMANCE TESTS
# ============================================================================

class TestPerformance:
    """Test suite for performance benchmarks."""
    
    def test_prediction_speed(self, spark, test_data):
        """Test that prediction speed is acceptable."""
        import time
        
        dt_model = DecisionTreeClassificationModel.load(f"{MODEL_PATH_PREFIX}/decision_tree_model")
        
        test_sample = test_data.limit(1000)
        
        start_time = time.time()
        predictions = dt_model.transform(test_sample)
        predictions.count()  # Force evaluation
        elapsed_time = time.time() - start_time
        
        # Should predict 1000 samples in less than 5 seconds
        assert elapsed_time < 5, f"Prediction took {elapsed_time:.2f}s, expected < 5s"
    
    def test_model_size_reasonable(self):
        """Test that model sizes are reasonable."""
        import os
        
        model_paths = [
            f"{MODEL_PATH_PREFIX}/logistic_regression_model",
            f"{MODEL_PATH_PREFIX}/decision_tree_model",
            f"{MODEL_PATH_PREFIX}/random_forest_model",
            f"{MODEL_PATH_PREFIX}/mlp_model"
        ]
        
        max_size_mb = 500  # 500 MB maximum per model
        
        for model_path in model_paths:
            total_size = 0
            for dirpath, dirnames, filenames in os.walk(model_path):
                for filename in filenames:
                    filepath = os.path.join(dirpath, filename)
                    total_size += os.path.getsize(filepath)
            
            size_mb = total_size / (1024 * 1024)
            assert size_mb < max_size_mb, f"Model at {model_path} is {size_mb:.2f} MB, exceeds {max_size_mb} MB"


if __name__ == "__main__":
    """Run tests directly."""
    pytest.main([__file__, "-v", "--tb=short"])
