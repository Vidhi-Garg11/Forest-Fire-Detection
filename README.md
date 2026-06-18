# Forest Fire Project (Actual Dataset)

This project was prepared using the actual dataset you uploaded (file: `forestfires.csv`).

Contents:
- `cleaned_data/forest_fires_actual_cleaned.csv` - cleaned copy of the dataset.
- `cleaned_data/forest_fires_actual_cleaned_with_features.csv` - dataset with simple features (e.g., log-transformed area).
- `forest_fire_rf.pkl` - trained RandomForest model (if training was possible).
- `model/forest_fire_rf.pkl` - duplicate model file inside `model/` folder.
- `plots/actual_vs_predicted.png` - evaluation scatter plot.
- `run_train.py` - minimal script to re-train the model locally.
- `notebook.ipynb` - starter Jupyter notebook for deeper analysis.

How to use:
1. Open `notebook.ipynb` in Jupyter to explore the EDA and modeling steps.
2. Run `python run_train.py` to re-train the model.
3. Use `forest_fire_rf.pkl` to run predictions.

Notes:
- This project performs an example regression on the log-transformed `area` column if present.
- You can extend the notebook with feature selection, hyperparameter tuning, cross-validation, and better visualizations.

