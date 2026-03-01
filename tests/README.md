# NIDS Test Suite

Comprehensive test suite for the Network Intrusion Detection System pipeline.

## Test Coverage

The test suite covers:

- **Data Ingestion**: Data loading, schema validation, split proportions
- **Feature Engineering**: Feature vectors, missing values, transformations
- **Model Training**: Model files, loading, parameters, hyperparameters
- **Model Evaluation**: Predictions, accuracy, confusion matrices
- **Integration**: End-to-end pipeline, consistency checks
- **Performance**: Prediction speed, model size validation

## Running Tests

### Install pytest

```bash
pip install pytest pytest-cov
```

### Run all tests

```bash
cd code
pytest tests/test_pipeline.py -v
```

### Run specific test classes

```bash
# Data ingestion tests only
pytest tests/test_pipeline.py::TestDataIngestion -v

# Model evaluation tests only
pytest tests/test_pipeline.py::TestModelEvaluation -v
```

### Run with coverage report

```bash
pytest tests/test_pipeline.py --cov=. --cov-report=html
```

### Run specific test

```bash
pytest tests/test_pipeline.py::TestModelTraining::test_models_loadable -v
```

## Test Classes

1. **TestDataIngestion**: Validates data loading and preprocessing
2. **TestFeatureEngineering**: Tests feature transformation pipeline
3. **TestModelTraining**: Verifies model training and persistence
4. **TestModelEvaluation**: Tests model predictions and metrics
5. **TestPipelineIntegration**: End-to-end integration tests
6. **TestPerformance**: Performance benchmarks and validations

## Requirements

- PySpark 3.5.0+
- pytest 7.0+
- Trained models in `data/models/`
- Test data in `data/test_data_sampled.parquet`

## Expected Output

```
tests/test_pipeline.py::TestDataIngestion::test_data_files_exist PASSED    [ 2%]
tests/test_pipeline.py::TestDataIngestion::test_data_not_empty PASSED      [ 5%]
tests/test_pipeline.py::TestDataIngestion::test_data_schema PASSED         [ 7%]
...
============================== 40 passed in 45.23s ===============================
```

## Troubleshooting

**Issue**: Tests fail with "data not found"
- **Solution**: Ensure you've run all 4 notebooks first to generate data files

**Issue**: Tests fail with "model not found"
- **Solution**: Run notebook 3 (model_training) to train and save models

**Issue**: Spark initialization fails
- **Solution**: Check Java installation and SPARK_HOME environment variable

## CI/CD Integration

Add to GitHub Actions workflow:

```yaml
- name: Run tests
  run: |
    cd code
    pytest tests/test_pipeline.py -v --junitxml=test-results.xml
```
