# Soil Salinity Prediction

This repository contains code to prepare data, train a machine learning model, and run predictions for soil salinity using a tabular dataset (`soil_data.csv`). It also includes scripts to generate datasets, visualize results, and run a simple app.

## Features

- Train a model to predict soil salinity from features in `soil_data.csv`.
- Generate synthetic or processed datasets with `generate_dataset.py`.
- Plot training results and ROC curves with `plot_graphs.py` and `plot_roc.py`.
- Run predictions with `predict.py` and a small demo app `app.py`.

## Requirements

- Python 3.8 or newer
- Typical packages used: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `flask` (only if using `app.py`).

You can install common dependencies (example):

```bash
python -m pip install pandas numpy scikit-learn matplotlib seaborn joblib flask
```

## Files

- [app.py](app.py): Minimal web/demo app (Flask) to try predictions interactively.
- [generate_dataset.py](generate_dataset.py): Script to generate or preprocess datasets.
- [main.py](main.py): Entrypoint or experiment runner (project-specific).
- [plot_graphs.py](plot_graphs.py): Plot training metrics and data visualizations.
- [plot_roc.py](plot_roc.py): Plot ROC curves for classifiers.
- [predict.py](predict.py): Run model inference on new inputs or sample data.
- [train_model.py](train_model.py): Train and export the ML model (saves model file).
- [soil_data.csv](soil_data.csv): Dataset used for training and evaluation.

## Quick Usage

1. Prepare or generate dataset (optional):

```bash
python generate_dataset.py
```

2. Train the model:

```bash
python train_model.py
```

3. Run a prediction (example):

```bash
python predict.py
```

4. Plot graphs / ROC:

```bash
python plot_graphs.py
python plot_roc.py
```

5. Run the demo app (if available):

```bash
python app.py
```

## Notes

- Adjust paths, arguments, or hyperparameters directly in the scripts or add CLI flags as needed.
- If you want, I can create a `requirements.txt` and add example command-line arguments for the scripts.

## License

Add a license file if you plan to share this repository publicly.
