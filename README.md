# EcoType — Forest Cover Type Prediction

A complete, reproducible machine-learning project matching the uploaded EcoType assignment. It includes a Google Colab notebook, a reusable training script, a saved prediction pipeline, model comparison outputs, and a Streamlit interface.

## Deliverables

- `EcoType_Forest_Cover_Classification.ipynb` — beginner-friendly, cell-by-cell Colab workflow.
- `train_ecotype.py` — end-to-end Python training script for rerunning the project.
- `feature_engineering.py` — reusable engineered features used both during training and inference.
- `forest_cover_model.pkl` — saved selected model pipeline, label encoder, and app metadata.
- `app.py` — Streamlit UI with numeric fields and category dropdowns.
- `requirements.txt` — Python dependencies.
- `outputs/` — cleaned-data checks, class distributions, IQR outlier analysis, EDA plots, model comparison, full classwise reports, confusion matrices, feature importances, tuning results, and project summary.
- `cover_type (1).csv` — the supplied dataset so the project can be reproduced without searching for an external copy.

## Run in Google Colab

1. Upload `EcoType_Forest_Cover_Classification.ipynb` to Google Colab and run cells from top to bottom.
2. When prompted, select `cover_type (1).csv`.
3. The notebook installs required packages, completes EDA and model training, tunes the strongest baseline, saves the selected `.pkl` file, and creates a downloadable project bundle.

## Run the training script outside Colab

From the project directory:

```bash
python -m pip install -r requirements.txt
python train_ecotype.py "cover_type (1).csv"
```

## Run the Streamlit application

From the project directory, after the model artifact exists:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The app loads `forest_cover_model.pkl` and `feature_engineering.py` from the same folder. It inverse-transforms the encoded prediction back into the original `Cover_Type` name and can display predicted class probabilities.

## Important data and evaluation notes

- The assignment brief lists 145,891 rows, but the supplied CSV contains **145,890 rows × 13 columns**. The notebook reports the observed size; it does not invent a missing row.
- The supplied file has **zero missing values and zero exact duplicate rows**. The imputation steps remain inside the saved pipeline so it can also handle missing fields in future inference rows.
- `Cover_Type` already contains seven string labels. A `LabelEncoder` is fitted so the XGBoost-compatible target is numeric; predictions are inverse-transformed for display.
- The target is heavily imbalanced. The workflow splits the data first, then combines random under-sampling (cap of 2,500 per class) with random over-sampling on **training data only**. The full 29,178-row holdout split stays untouched and is used to compare every model.
- IQR is used to detect outliers. Terrain extremes are not blindly deleted because they can be legitimate geography; median/mode imputation and `RobustScaler` for the scale-sensitive models are used instead.
- Skewed distance measurements receive `log1p` transforms; the signed log is used for vertical hydrology distance. Derived features include Euclidean hydrology distance and hillshade differences/mean.
- One-hot encoding and low-variance filtering are inside each saved scikit-learn pipeline, so the same transformations are reused by the Streamlit app. The Random Forest importance plot identifies the most predictive transformed inputs.
- Model selection uses macro-F1 as the primary criterion due to class imbalance, while also reporting accuracy, balanced accuracy, and weighted-F1. Hyperparameter tuning is evaluated on the same untouched test set. The project retains the baseline if tuning makes the held-out macro-F1 worse.

## Observed results from the supplied CSV

On the full held-out test split, the baseline Random Forest achieved approximately **0.833 accuracy** and **0.803 macro-F1**. XGBoost achieved approximately **0.834 accuracy** and **0.795 macro-F1**. The tuned Random Forest candidate was slightly worse on held-out macro-F1, so the untuned baseline Random Forest was retained for deployment. Exact metrics and all classwise results are in `outputs/` and are regenerated when the notebook/script runs.

These scores are estimates for this dataset and split; they are not guarantees of real-world forest-classification accuracy or assignment marks.
