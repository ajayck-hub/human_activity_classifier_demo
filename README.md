# Human Activity Smartphone Data Classifier

Analyzes and identifies human movement patterns (Walking, Laying, Standing) utilizing a large-scale Smartphone Sensor Dataset with the help of a Random Forest Classifier model.

## Features
- **Data Intake Pipeline**: Employs pandas to process the dataset (`har_data_train.csv`).
- **Classification Modeling**: Sets up an ensemble learning algorithm using `RandomForestClassifier` with 100 decision trees to correctly determine physical patterns.
- **Visual Assessment**: Crafts a Confusion Matrix using Seaborn mapping for explicit categorical performance checking.
- **Robust Metrics**: Formats accuracy percentage alongside the weighted Precision, Recall, and F1-Scores.

## Prerequisites
- Python 3.x
- `pandas`
- `scikit-learn`
- `seaborn`
- `matplotlib`

## Usage
Ensure the `har_data_train.csv` file is available in the same repository as the script, and then execute:

```bash
python human_activity_smartphone_data.py
```

Wait while the ensemble process evaluates the validation dataset logic, and it will eventually plot real-world data estimations (Activity status evaluation graph).
