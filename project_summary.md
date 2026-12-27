# EcoType: Forest Cover Type Prediction — Results Summary

## Dataset and data quality

- Supplied file: `cover_type (1).csv`.
- Observed shape: **145,890 rows × 13 columns**; the assignment brief lists 145,891 rows, so the supplied file has one fewer row. No rows were invented.
- Target: `Cover_Type`, comprising seven forest-cover labels already represented as strings in the file.
- Missing cells: **0**. Exact duplicate rows: **0**.
- The most common label is Lodgepole Pine (103,071 rows); the least common labels have 2,160 rows each. This is severe class imbalance.
- The data are split stratified into 116,712 training and 29,178 test rows. Every model metric reported below uses the **complete untouched 29,178-row holdout**.

## Preprocessing and feature engineering

- Numeric features use median imputation in the saved model pipeline; categorical wilderness/soil codes use most-frequent imputation and one-hot encoding. Current source data has no missing values, but the pipeline handles missing future inputs.
- Outliers are detected using the IQR rule. They are flagged and summarized, rather than indiscriminately deleted, because some extreme terrain measurements may be genuine.
- Skewed non-negative distance variables receive `log1p`; vertical distance uses signed `log1p(abs(x))` to preserve negative direction.
- Derived features include Euclidean distance to hydrology and hillshade contrasts/mean.
- To manage training cost while addressing the imbalanced target, only training data are capped at 2,500 rows per class using random under-sampling and random over-sampling. Test records are never resampled.
- Categorical encoding, low-variance filtering, feature engineering and any scaling are stored in each pipeline. The inference app uses the same pipeline as training.

## Baseline model comparison

| Model               |   Accuracy |   Balanced_Accuracy |   Macro_Precision |   Macro_Recall |   Macro_F1 |   Weighted_F1 |   Train_Seconds |
|:--------------------|-----------:|--------------------:|------------------:|---------------:|-----------:|--------------:|----------------:|
| Random Forest       |   0.832545 |            0.891341 |          0.755773 |       0.891341 |   0.803003 |      0.841834 |       2.05343   |
| XGBoost             |   0.833573 |            0.882725 |          0.74882  |       0.882725 |   0.794585 |      0.843051 |       1.86336   |
| Decision Tree       |   0.803482 |            0.846417 |          0.713813 |       0.846417 |   0.757268 |      0.81476  |       0.262876  |
| K-Nearest Neighbors |   0.688532 |            0.818331 |          0.640172 |       0.818331 |   0.681483 |      0.716576 |       0.0636275 |
| Logistic Regression |   0.679485 |            0.748047 |          0.611519 |       0.748047 |   0.643631 |      0.709887 |       4.16647   |

**Selection rule:** macro-F1 is the primary selection metric because a high accuracy alone could hide poor performance on minority forest types. Balanced accuracy, macro precision/recall and weighted-F1 are included for context.

## Hyperparameter tuning

- RandomizedSearchCV evaluated Random Forest options with 3-fold stratified cross-validation, using macro-F1 as the scoring metric (4 parameter combinations sampled).
- Best CV macro-F1: **0.8936**.
- Best settings: `n_estimators=120`, `max_depth=20`, `min_samples_leaf=2`, `max_features=sqrt`.
- Tuned model held-out accuracy: **0.8208**; macro-F1: **0.7908**.
- The tuned candidate was **not** selected because its held-out macro-F1 is lower than the baseline Random Forest; the model is selected using the held-out comparison requested by the brief, not by CV score alone.

## Selected model performance

- Selected deployment model: **Baseline Random Forest**.
- Accuracy: **0.8325**
- Balanced accuracy / macro recall: **0.8913**
- Macro precision: **0.7558**
- Macro-F1: **0.8030**
- Weighted-F1: **0.8418**

## Most important transformed features

| feature                                     |   importance |
|:--------------------------------------------|-------------:|
| numeric__Elevation                          |    0.205445  |
| numeric__Horizontal_Distance_To_Roadways    |    0.0934826 |
| numeric__Horizontal_Distance_To_Fire_Points |    0.0754996 |
| categorical__Wilderness_Area_1              |    0.0566271 |
| numeric__Distance_To_Hydrology              |    0.0475204 |
| numeric__Horizontal_Distance_To_Hydrology   |    0.0401725 |
| categorical__Wilderness_Area_4              |    0.0401324 |
| numeric__Vertical_Distance_To_Hydrology     |    0.0371952 |
| numeric__Hillshade_Noon_minus_3pm           |    0.0324802 |
| numeric__Hillshade_9am                      |    0.0318024 |

Elevation is the strongest feature by Random Forest impurity-based importance. Feature importance describes predictive contribution in the fitted model; it does not establish causation.

## Per-class evaluation

See `classification_report_selected_model.csv` for precision, recall, F1 and support for every cover type, and `model_confusion_matrices.png` / `outputs/` for confusion-matrix evidence.

## Deliverables and deployment

- Colab notebook: `EcoType_Forest_Cover_Classification.ipynb`.
- Train script: `train_ecotype.py`; reusable feature engineering: `feature_engineering.py`.
- Saved artifact: `forest_cover_model.pkl` includes the fitted pipeline, target `LabelEncoder` and app metadata. The Streamlit app inverse-transforms the encoded prediction to the original class label.
- Interface: `app.py`, with numeric controls for all 10 continuous fields and dropdowns for wilderness and soil category.
- Reproduce from the project folder: `python -m pip install -r requirements.txt`, then `python train_ecotype.py "cover_type (1).csv"`.
- Launch the UI: `streamlit run app.py`.

## Limitations

- Random under-sampling caps the very large class to reduce compute, potentially removing useful within-class variation. The held-out test remains at the original class distribution.
- The Aspen class has high recall but lower precision than common classes; review the class-wise report rather than relying on overall accuracy only.
- The observed split results are estimates on this provided dataset. They do not guarantee real-world generalization or assignment grades.
