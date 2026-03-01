# Network Intrusion Detection System (NIDS)

A distributed machine learning system for network intrusion detection using **Apache Spark** and **PySpark MLlib**. This project implements multiple ML algorithms to classify network traffic and detect cyber threats with high accuracy.

## 🎯 Overview

This system analyzes network traffic data to identify potential security threats using big data processing and machine learning techniques. Built on Apache Spark for scalability, it processes large-scale network datasets and trains multiple classification models for intrusion detection.

## ✨ Key Features

- **Distributed Processing**: Leverages Apache Spark for handling large-scale network traffic data
- **Multiple ML Models**: Implements 4 classification algorithms (Logistic Regression, Decision Tree, Random Forest, Neural Network)
- **Feature Engineering**: Advanced feature extraction and transformation pipeline
- **High Accuracy**: Achieves 98%+ accuracy on test data
- **Scalable Architecture**: Designed for big data environments with optimized memory management
- **Comprehensive Evaluation**: Detailed performance metrics, confusion matrices, and feature importance analysis

## 🛠️ Technology Stack

- **Framework**: Apache Spark 3.5.0
- **Language**: Python 3.12
- **ML Library**: PySpark MLlib
- **Environment**: Jupyter Notebooks
- **Visualization**: Pandas, Matplotlib, Seaborn

## 📊 Dataset

- **Source**: Network traffic data (10 CSV files, ~6.5GB total)
- **Records**: 9.99M samples (1.5M used for training optimization)
- **Features**: 84 original features + 6 engineered features
- **Classes**: 15 different attack types and normal traffic
- **Split**: 70% Train / 15% Validation / 15% Test

## 🚀 Getting Started

### Prerequisites

```bash
# Python 3.12+
# Apache Spark 3.5.0
# Java 11+
```

### Installation

```bash
# Install PySpark
pip install pyspark==3.5.0

# Install additional dependencies
pip install pandas numpy matplotlib seaborn jupyter
```

### Usage

1. **Data Ingestion**: Load and sample network traffic data
   ```bash
   jupyter notebook code/notebooks/1_data_ingestion.ipynb
   ```

2. **Feature Engineering**: Process and transform features
   ```bash
   jupyter notebook code/notebooks/2_feature_engineering.ipynb
   ```

3. **Model Training**: Train multiple ML models
   ```bash
   jupyter notebook code/notebooks/3_model_training.ipynb
   ```

4. **Evaluation**: Evaluate model performance
   ```bash
   jupyter notebook code/notebooks/4_evaluation.ipynb
   ```

Alternatively, run the complete pipeline:
```bash
python code/scripts/run_pipeline.py
```

## 📈 Model Performance

| Model | Test Accuracy | F1-Score | Prediction Time |
|-------|--------------|----------|-----------------|
| **Decision Tree** | **98.31%** | **97.80%** | 0.10s |
| Multilayer Perceptron | 85.07% | 78.21% | 0.05s |
| Random Forest | 95.56% | 94.39% | 0.07s |
| Logistic Regression | 93.39% | 91.39% | 0.25s |

**Best Model**: Decision Tree Classifier with **98.31% accuracy** on test set.

## 🔍 Key Insights

- **Top Features**: `Init_Fwd_Win_Byts`, `Fwd_Seg_Size_Min`, `Dst_Port`, `Flow_IAT_Max`
- **Training Time**: ~17 minutes for 4 models on 1.05M records
- **Scalability**: Optimized for distributed processing with 8GB driver/executor memory
- **Feature Engineering**: 88 total features (84 original + 6 engineered)

## 📝 Notebooks Overview

1. **Data Ingestion**: Loads 10M records, applies sampling, handles missing values
2. **Feature Engineering**: Creates derived features, standardizes data, splits datasets
3. **Model Training**: Trains 4 ML models with hyperparameter optimization
4. **Evaluation**: Comprehensive analysis with confusion matrices and performance metrics

## 🤝 Contributing

This project was developed as part of a Big Data and Machine Learning coursework.


