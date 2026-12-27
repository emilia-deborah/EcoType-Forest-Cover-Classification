"""End-to-end EcoType training script. The Colab notebook explains each section."""
from pathlib import Path
import json, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, RobustScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
                             recall_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler
from xgboost import XGBClassifier
from feature_engineering import (ForestFeatureEngineer, RAW_NUMERIC_COLUMNS,
                                 CATEGORICAL_COLUMNS, ENGINEERED_NUMERIC_COLUMNS,
                                 RAW_FEATURE_COLUMNS)

SEED = 42
MAX_TRAIN_SAMPLES_PER_CLASS = 2500
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
np.random.seed(SEED)
warnings.filterwarnings('ignore', category=FutureWarning)

# Load supplied CSV. Use --data path as first arg if desired.
import sys
if len(sys.argv) > 1:
    data_path = Path(sys.argv[1])
else:
    data_path = ROOT / 'cover_type (1).csv'
    if not data_path.exists():
        data_path = Path('/mnt/data/cover_type (1).csv')
if not data_path.exists():
    raise FileNotFoundError(f'Cannot find dataset at {data_path}. Supply its path as a command-line argument.')

df = pd.read_csv(data_path)
df.columns = df.columns.str.strip()
TARGET = 'Cover_Type'
if TARGET not in df.columns:
    raise ValueError(f"Expected target column '{TARGET}'. Found columns: {df.columns.tolist()}")
missing_required = [c for c in RAW_FEATURE_COLUMNS + [TARGET] if c not in df.columns]
if missing_required:
    raise ValueError(f'Missing required columns: {missing_required}')
df = df[RAW_FEATURE_COLUMNS + [TARGET]].copy()
print(f'Dataset loaded: {df.shape[0]:,} rows x {df.shape[1]} columns')
print('Missing values total before cleaning:', int(df.isna().sum().sum()))
print('Duplicate rows before cleaning:', int(df.duplicated().sum()))
print('Dataset information:')
df.info()
print('Descriptive statistics for numeric fields:\n', df.describe().T.to_string())

# Data quality and class distribution files.
quality = pd.DataFrame({
    'dtype': df.dtypes.astype(str),
    'missing_count': df.isna().sum(),
    'missing_percent': (df.isna().mean() * 100).round(3),
    'unique_values': df.nunique(dropna=True),
})
quality.to_csv(OUT / 'data_quality_summary.csv')
df = df.drop_duplicates().reset_index(drop=True)
class_counts = df[TARGET].value_counts()
class_counts.rename_axis('Cover_Type').reset_index(name='count').to_csv(OUT / 'class_distribution.csv', index=False)
print('Shape after exact duplicate removal:', df.shape)
print('\nTarget distribution:\n', class_counts.to_string())

# EDA plots.
sns.set_theme(style='whitegrid')
plt.figure(figsize=(11, 6))
order = df[TARGET].value_counts().index
sns.countplot(data=df, y=TARGET, order=order, color='steelblue')
plt.title('Forest cover type distribution')
plt.xlabel('Record count'); plt.ylabel('Cover type'); plt.tight_layout()
plt.savefig(OUT / 'target_class_distribution.png', dpi=160); plt.close()

numeric_for_eda = df[RAW_NUMERIC_COLUMNS]
fig, axes = plt.subplots(5, 2, figsize=(14, 18))
for ax, col in zip(axes.flat, RAW_NUMERIC_COLUMNS):
    sns.histplot(df[col].dropna(), bins=35, ax=ax, kde=False, color='steelblue')
    ax.set_title(col.replace('_', ' '), fontsize=9)
plt.suptitle('Univariate feature distributions', y=1.002)
plt.tight_layout(); plt.savefig(OUT / 'numeric_feature_histograms.png', dpi=160, bbox_inches='tight'); plt.close()

fig, axes = plt.subplots(5, 2, figsize=(14, 18))
for ax, col in zip(axes.flat, RAW_NUMERIC_COLUMNS):
    sns.boxplot(x=df[col], ax=ax, fliersize=1, color='skyblue')
    ax.set_title(col.replace('_', ' '), fontsize=9)
plt.suptitle('Numeric feature boxplots for IQR outlier inspection', y=1.002)
plt.tight_layout(); plt.savefig(OUT / 'numeric_feature_boxplots.png', dpi=160, bbox_inches='tight'); plt.close()

plt.figure(figsize=(12, 9))
sns.heatmap(df[RAW_NUMERIC_COLUMNS].corr(), cmap='coolwarm', center=0, annot=False, square=False)
plt.title('Correlation heatmap: original continuous features')
plt.tight_layout(); plt.savefig(OUT / 'correlation_heatmap.png', dpi=160); plt.close()


# Categorical feature frequency plots help check how wilderness and soil categories are represented.
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
sns.countplot(data=df, x='Wilderness_Area', ax=axes[0], color='steelblue')
axes[0].set_title('Records by wilderness area')
axes[0].set_xlabel('Wilderness area category')
axes[0].set_ylabel('Record count')
sns.countplot(data=df, x='Soil_Type', ax=axes[1], color='steelblue')
axes[1].set_title('Records by soil type')
axes[1].set_xlabel('Soil type category')
axes[1].set_ylabel('Record count')
axes[1].tick_params(axis='x', rotation=90)
plt.tight_layout(); plt.savefig(OUT / 'categorical_feature_distributions.png', dpi=160, bbox_inches='tight'); plt.close()

# Bivariate relationships on a reproducible sample keep the boxplots readable.
eda_sample = df.sample(n=min(12000, len(df)), random_state=SEED)
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sns.boxplot(data=eda_sample, x=TARGET, y='Elevation', order=list(order), ax=axes[0], color='skyblue', fliersize=1)
axes[0].set_title('Elevation by forest cover type (sample)')
axes[0].tick_params(axis='x', rotation=45)
sns.boxplot(data=eda_sample, x=TARGET, y='Horizontal_Distance_To_Roadways', order=list(order), ax=axes[1], color='skyblue', fliersize=1)
axes[1].set_title('Distance to roadways by forest cover type (sample)')
axes[1].tick_params(axis='x', rotation=45)
plt.tight_layout(); plt.savefig(OUT / 'bivariate_cover_type_boxplots.png', dpi=160, bbox_inches='tight'); plt.close()

# Flag outliers with IQR; preserve possible legitimate terrain extremes.
q1 = numeric_for_eda.quantile(0.25)
q3 = numeric_for_eda.quantile(0.75)
iqr = q3 - q1
outlier_rows = []
for col in RAW_NUMERIC_COLUMNS:
    lower, upper = q1[col] - 1.5 * iqr[col], q3[col] + 1.5 * iqr[col]
    count = int(((df[col] < lower) | (df[col] > upper)).sum())
    outlier_rows.append({'feature': col, 'q1': q1[col], 'q3': q3[col], 'iqr': iqr[col],
                         'lower_bound': lower, 'upper_bound': upper,
                         'outlier_count': count, 'outlier_percent': count / len(df) * 100})
outlier_summary = pd.DataFrame(outlier_rows).sort_values('outlier_percent', ascending=False)
outlier_summary.to_csv(OUT / 'iqr_outlier_summary.csv', index=False)
print('\nIQR outlier summary:\n', outlier_summary[['feature','outlier_count','outlier_percent']].to_string(index=False))

# Encode target for model training; retain class names for inverse transformation.
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df[TARGET].astype(str))
X = df[RAW_FEATURE_COLUMNS].copy()
class_mapping = pd.DataFrame({'encoded_target': np.arange(len(label_encoder.classes_)),
                              'Cover_Type': label_encoder.classes_})
class_mapping.to_csv(OUT / 'target_label_mapping.csv', index=False)
print('\nTarget label mapping:\n', class_mapping.to_string(index=False))

# Split BEFORE any resampling. All final metrics use the untouched holdout set.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)
print(f'\nTrain split: {X_train.shape[0]:,}; held-out test split: {X_test.shape[0]:,}')
# Evaluate every model on the complete untouched holdout split. The dense,
# batched preprocessing keeps KNN memory use manageable without shrinking the test set.
X_test_eval = X_test.reset_index(drop=True)
y_test_eval = np.asarray(y_test)
print(f'All model metrics use the complete untouched test split: {len(X_test_eval):,} rows.')

# Under-sample only the largest classes to cap computation, then random over-sample
# the remaining classes to the same target count. Both happen only on training data.
train_counts = pd.Series(y_train).value_counts().sort_index()
under_strategy = {int(cls): int(min(count, MAX_TRAIN_SAMPLES_PER_CLASS))
                  for cls, count in train_counts.items()}
rus = RandomUnderSampler(sampling_strategy=under_strategy, random_state=SEED)
X_capped, y_capped = rus.fit_resample(X_train, y_train)
capped_counts = pd.Series(y_capped).value_counts().sort_index()
over_strategy = {int(cls): MAX_TRAIN_SAMPLES_PER_CLASS
                 for cls, count in capped_counts.items() if int(count) < MAX_TRAIN_SAMPLES_PER_CLASS}
ros = RandomOverSampler(sampling_strategy=over_strategy, random_state=SEED)
X_train_bal, y_train_bal = ros.fit_resample(X_capped, y_capped)
resampled_counts = pd.Series(y_train_bal).value_counts().sort_index()
resample_table = pd.DataFrame({
    'Cover_Type': label_encoder.inverse_transform(resampled_counts.index.to_numpy()),
    'balanced_train_count': resampled_counts.to_numpy()
})
resample_table.to_csv(OUT / 'balanced_training_distribution.csv', index=False)
print('\nBalanced training counts:\n', resample_table.to_string(index=False))

# Preprocessing. Numeric columns are imputed; LR and KNN also use robust scaling.
def build_preprocessor(scale_numeric=False):
    numeric_steps = [('imputer', SimpleImputer(strategy='median'))]
    if scale_numeric:
        numeric_steps.append(('scaler', RobustScaler()))
    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore')),
    ])
    return ColumnTransformer([
        ('numeric', numeric_pipe, ENGINEERED_NUMERIC_COLUMNS),
        ('categorical', categorical_pipe, CATEGORICAL_COLUMNS),
    ], remainder='drop', verbose_feature_names_out=True, sparse_threshold=0.0)

def build_model_pipeline(estimator, scale_numeric=False):
    return Pipeline([
        ('feature_engineering', ForestFeatureEngineer()),
        ('preprocessor', build_preprocessor(scale_numeric=scale_numeric)),
        ('low_variance_filter', VarianceThreshold(threshold=0.0)),
        ('classifier', estimator),
    ])

def predict_in_batches(pipeline, features, batch_size=1000):
    """Predict in small chunks so KNN does not allocate a huge distance matrix."""
    chunks = []
    for start in range(0, len(features), batch_size):
        chunks.append(pipeline.predict(features.iloc[start:start + batch_size]))
    return np.concatenate(chunks)

models = {
    'Random Forest': (RandomForestClassifier(n_estimators=120, min_samples_leaf=1,
                       max_features='sqrt', random_state=SEED, n_jobs=4), False),
    'Decision Tree': (DecisionTreeClassifier(random_state=SEED, min_samples_leaf=2), False),
    'Logistic Regression': (LogisticRegression(max_iter=1200, solver='lbfgs', random_state=SEED), True),
    'K-Nearest Neighbors': (KNeighborsClassifier(n_neighbors=7, weights='distance', n_jobs=2), True),
    'XGBoost': (XGBClassifier(n_estimators=120, max_depth=6, learning_rate=0.1,
                  subsample=0.85, colsample_bytree=0.85, objective='multi:softprob',
                  eval_metric='mlogloss', tree_method='hist', random_state=SEED, n_jobs=2), False),
}

metrics_rows = []
classification_reports = {}
fitted_models = {}
predictions = {}
all_labels = np.arange(len(label_encoder.classes_))
for name, (estimator, scale_numeric) in models.items():
    print(f'\nTraining {name} ...')
    pipe = build_model_pipeline(estimator, scale_numeric)
    # All five models train on the same balanced training set for a fair comparison.
    start = time.time()
    pipe.fit(X_train_bal, y_train_bal)
    train_seconds = time.time() - start
    pred = predict_in_batches(pipe, X_test_eval, batch_size=1000)
    metrics_rows.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test_eval, pred),
        'Balanced_Accuracy': balanced_accuracy_score(y_test_eval, pred),
        'Macro_Precision': precision_score(y_test_eval, pred, average='macro', zero_division=0),
        'Macro_Recall': recall_score(y_test_eval, pred, average='macro', zero_division=0),
        'Macro_F1': f1_score(y_test_eval, pred, average='macro', zero_division=0),
        'Weighted_F1': f1_score(y_test_eval, pred, average='weighted', zero_division=0),
        'Train_Seconds': train_seconds,
    })
    fitted_models[name] = pipe
    predictions[name] = pred
    classification_reports[name] = classification_report(
        y_test_eval, pred, labels=all_labels, target_names=label_encoder.classes_,
        zero_division=0, output_dict=True
    )
    pd.DataFrame(classification_reports[name]).T.to_csv(OUT / f'classification_report_{name.lower().replace(" ", "_").replace("-", "")}.csv')
    print(f"  accuracy={metrics_rows[-1]['Accuracy']:.4f}; macro-F1={metrics_rows[-1]['Macro_F1']:.4f}; train={train_seconds:.1f}s")

comparison = pd.DataFrame(metrics_rows).sort_values(['Macro_F1', 'Accuracy'], ascending=False).reset_index(drop=True)
comparison.to_csv(OUT / 'model_comparison.csv', index=False)
print('\nModel comparison (ranked by macro-F1, then accuracy):\n', comparison.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

# Confusion matrices for all five models, using the same untouched test set.
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
for ax, (name, pred) in zip(axes.flat, predictions.items()):
    cm = confusion_matrix(y_test_eval, pred, labels=all_labels, normalize=None)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
    disp.plot(ax=ax, cmap='Blues', values_format='d', xticks_rotation=75, colorbar=False)
    ax.set_title(name)
for ax in axes.flat[len(predictions):]:
    ax.axis('off')
plt.suptitle('Confusion matrices on the held-out test set', y=1.01)
plt.tight_layout(); plt.savefig(OUT / 'model_confusion_matrices.png', dpi=160, bbox_inches='tight'); plt.close()

# Feature importance from the baseline Random Forest, including encoded categories.
rf_pipe = fitted_models['Random Forest']
feature_names = rf_pipe.named_steps['preprocessor'].get_feature_names_out()
selected_mask = rf_pipe.named_steps['low_variance_filter'].get_support()
selected_feature_names = feature_names[selected_mask]
importance_values = rf_pipe.named_steps['classifier'].feature_importances_
importance_df = pd.DataFrame({'feature': selected_feature_names, 'importance': importance_values}).sort_values('importance', ascending=False)
importance_df.to_csv(OUT / 'feature_importances.csv', index=False)
plt.figure(figsize=(11, 8))
sns.barplot(data=importance_df.head(20), x='importance', y='feature', color='steelblue')
plt.title('Top 20 Random Forest feature importances')
plt.xlabel('Importance'); plt.ylabel('Transformed feature'); plt.tight_layout()
plt.savefig(OUT / 'feature_importances_top20.png', dpi=160); plt.close()
print('\nTop 15 features:\n', importance_df.head(15).to_string(index=False, float_format=lambda x: f'{x:.4f}'))
print(f'\nLow-variance filter removed {int((~selected_mask).sum())} constant feature(s) out of {len(feature_names)} encoded columns.')

# Transform audit: compare skewness before and after deterministic distance transforms.
engineered_train = ForestFeatureEngineer().fit_transform(X_train)
skew_rows = []
for col in ['Horizontal_Distance_To_Hydrology','Vertical_Distance_To_Hydrology',
            'Horizontal_Distance_To_Roadways','Horizontal_Distance_To_Fire_Points']:
    skew_rows.append({'feature': col, 'skewness_before': X_train[col].skew(),
                      'skewness_after': engineered_train[col].skew()})
pd.DataFrame(skew_rows).to_csv(OUT / 'skewness_transform_check.csv', index=False)

# Tune the model with highest baseline macro-F1 using stratified CV.
best_baseline_name = comparison.loc[0, 'Model']
best_baseline_pipe = fitted_models[best_baseline_name]
print(f'\nBest baseline model by macro-F1: {best_baseline_name}')
param_distributions = {
    'Random Forest': {
        'classifier__n_estimators': [80, 120],
        'classifier__max_depth': [12, 20],
        'classifier__min_samples_leaf': [2, 4],
        'classifier__max_features': ['sqrt'],
    },
    'Decision Tree': {
        'classifier__max_depth': [None, 16, 24, 32],
        'classifier__min_samples_leaf': [1, 2, 4, 8],
        'classifier__criterion': ['gini', 'entropy', 'log_loss'],
    },
    'Logistic Regression': {
        'classifier__C': [0.1, 1.0, 3.0, 10.0],
        'classifier__class_weight': [None, 'balanced'],
    },
    'K-Nearest Neighbors': {
        'classifier__n_neighbors': [5, 7, 11, 15],
        'classifier__weights': ['uniform', 'distance'],
        'classifier__p': [1, 2],
    },
    'XGBoost': {
        'classifier__n_estimators': [120, 180, 240],
        'classifier__max_depth': [4, 6, 8],
        'classifier__learning_rate': [0.05, 0.1],
        'classifier__subsample': [0.8, 1.0],
        'classifier__colsample_bytree': [0.8, 1.0],
        'classifier__reg_lambda': [1.0, 3.0],
    },
}
search = RandomizedSearchCV(
    estimator=best_baseline_pipe,
    param_distributions=param_distributions[best_baseline_name],
    n_iter=4, scoring='f1_macro', cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
    refit=True, n_jobs=1, random_state=SEED, verbose=2, error_score='raise'
)
search.fit(X_train_bal, y_train_bal)
final_model = search.best_estimator_
print('Best tuning parameters:', search.best_params_)
print(f'Best CV macro-F1: {search.best_score_:.4f}')

tuned_model = search.best_estimator_
tuned_pred = predict_in_batches(tuned_model, X_test_eval, batch_size=1000)
tuned_metrics = {
    'Model': f'Tuned {best_baseline_name}',
    'Accuracy': accuracy_score(y_test_eval, tuned_pred),
    'Balanced_Accuracy': balanced_accuracy_score(y_test_eval, tuned_pred),
    'Macro_Precision': precision_score(y_test_eval, tuned_pred, average='macro', zero_division=0),
    'Macro_Recall': recall_score(y_test_eval, tuned_pred, average='macro', zero_division=0),
    'Macro_F1': f1_score(y_test_eval, tuned_pred, average='macro', zero_division=0),
    'Weighted_F1': f1_score(y_test_eval, tuned_pred, average='weighted', zero_division=0),
}
pd.DataFrame([tuned_metrics]).to_csv(OUT / 'tuned_model_metrics.csv', index=False)
pd.DataFrame(classification_report(y_test_eval, tuned_pred, labels=all_labels,
                                  target_names=label_encoder.classes_, zero_division=0,
                                  output_dict=True)).T.to_csv(OUT / 'classification_report_tuned_model.csv')
print('Best tuning parameters:', search.best_params_)
print(f'Best cross-validation macro-F1: {search.best_score_:.4f}')
print('Tuned model metrics on the complete untouched holdout test split:\n', pd.Series(tuned_metrics).to_string())

# A tuned model is not automatically better on unseen data. Compare it with the
# best baseline on the same held-out sample and keep whichever performs better.
baseline_pred = predictions[best_baseline_name]
baseline_metrics = {
    'Model': best_baseline_name,
    'Accuracy': accuracy_score(y_test_eval, baseline_pred),
    'Balanced_Accuracy': balanced_accuracy_score(y_test_eval, baseline_pred),
    'Macro_Precision': precision_score(y_test_eval, baseline_pred, average='macro', zero_division=0),
    'Macro_Recall': recall_score(y_test_eval, baseline_pred, average='macro', zero_division=0),
    'Macro_F1': f1_score(y_test_eval, baseline_pred, average='macro', zero_division=0),
    'Weighted_F1': f1_score(y_test_eval, baseline_pred, average='weighted', zero_division=0),
}
if (tuned_metrics['Macro_F1'] > baseline_metrics['Macro_F1'] or
        (np.isclose(tuned_metrics['Macro_F1'], baseline_metrics['Macro_F1']) and
         tuned_metrics['Accuracy'] >= baseline_metrics['Accuracy'])):
    selected_model = tuned_model
    selected_pred = tuned_pred
    selected_metrics = tuned_metrics.copy()
    selected_model_name = f'Tuned {best_baseline_name}'
else:
    selected_model = best_baseline_pipe
    selected_pred = baseline_pred
    selected_metrics = baseline_metrics.copy()
    selected_model_name = f'Baseline {best_baseline_name} (kept; tuning did not improve holdout macro-F1)'

pd.DataFrame([selected_metrics]).to_csv(OUT / 'selected_model_metrics.csv', index=False)
pd.DataFrame(classification_report(y_test_eval, selected_pred, labels=all_labels,
                                  target_names=label_encoder.classes_, zero_division=0,
                                  output_dict=True)).T.to_csv(OUT / 'classification_report_selected_model.csv')
print('Selected final model:', selected_model_name)
print('Selected model metrics:\n', pd.Series(selected_metrics).to_string())
print('Selected model classification report:\n', classification_report(y_test_eval, selected_pred,
      labels=all_labels, target_names=label_encoder.classes_, zero_division=0))

# Metadata makes the app's numeric fields sensible and preserves the target mapping.
numeric_defaults = {c: float(df[c].median()) for c in RAW_NUMERIC_COLUMNS}
numeric_min = {c: float(df[c].min()) for c in RAW_NUMERIC_COLUMNS}
numeric_max = {c: float(df[c].max()) for c in RAW_NUMERIC_COLUMNS}
metadata = {
    'project': 'EcoType: Forest Cover Type Prediction Using Machine Learning',
    'dataset_rows_after_duplicate_removal': int(len(df)),
    'dataset_columns': int(df.shape[1]),
    'held_out_test_split_rows': int(len(X_test)),
    'evaluation_sample_rows': int(len(X_test_eval)),
    'target_column': TARGET,
    'selected_model': selected_model_name,
    'selection_note': 'Tuned candidate was retained only if it improved held-out macro-F1; otherwise the stronger baseline was saved.',
    'best_baseline_model': best_baseline_name,
    'best_cv_macro_f1': float(search.best_score_),
    'tuning_best_params': {k: (None if v is None else str(v) if not isinstance(v, (str, int, float, bool)) else v)
                    for k, v in search.best_params_.items()},
    'test_accuracy': float(selected_metrics['Accuracy']),
    'test_balanced_accuracy': float(selected_metrics['Balanced_Accuracy']),
    'test_macro_f1': float(selected_metrics['Macro_F1']),
    'test_weighted_f1': float(selected_metrics['Weighted_F1']),
    'numeric_defaults': numeric_defaults,
    'numeric_min': numeric_min,
    'numeric_max': numeric_max,
    'wilderness_values': sorted(int(v) for v in df['Wilderness_Area'].dropna().unique()),
    'soil_values': sorted(int(v) for v in df['Soil_Type'].dropna().unique()),
    'target_classes': label_encoder.classes_.tolist(),
    'random_seed': SEED,
    'max_samples_per_training_class_after_sampling': MAX_TRAIN_SAMPLES_PER_CLASS,
    'evaluation_note': 'All five models evaluated on the complete untouched holdout split.'
}
artifact = {'model': selected_model, 'label_encoder': label_encoder, 'metadata': metadata}
joblib.dump(artifact, ROOT / 'forest_cover_model.pkl', compress=3)
with open(OUT / 'run_summary.json', 'w', encoding='utf-8') as f:
    json.dump({'baseline_comparison': comparison.to_dict(orient='records'),
               'tuned_metrics': tuned_metrics, 'selected_metrics': selected_metrics, 'metadata': metadata}, f, indent=2)

# Lightweight report text.
report_lines = [
    '# EcoType run summary', '',
    f'- Observed dataset shape after duplicate removal: {df.shape[0]:,} rows x {df.shape[1]} columns.',
    f'- Target classes: {len(label_encoder.classes_)}.',
    f'- Train/test split: {len(X_train):,}/{len(X_test):,} records before resampling.',
    f'- Every model is evaluated on the complete {len(X_test_eval):,}-row untouched holdout split.',
    f'- Balanced training set size after capped under-sampling + random over-sampling: {len(X_train_bal):,}.',
    '- Missing values are handled in model pipelines with median/mode imputation.',
    '- IQR outliers are flagged; potential valid terrain extremes are retained; robust scaling is used for LR and KNN.',
    '- Distance skewness is handled with log transforms, with signed log for vertical hydrology distance.',
    f'- Best baseline model by macro-F1: {best_baseline_name}.',
    f'- Tuned candidate held-out macro-F1: {tuned_metrics["Macro_F1"]:.4f}.',
    f'- Selected final model: {selected_model_name}.',
    f'- Best CV macro-F1: {search.best_score_:.4f}.',
    f'- Selected model held-out accuracy: {selected_metrics["Accuracy"]:.4f} (on the complete untouched holdout test split).',
    f'- Selected model held-out macro-F1: {selected_metrics["Macro_F1"]:.4f}.',
    '', '## Model comparison', '', comparison.to_markdown(index=False), '',
    '## Selected model classification report', '',
    '```text\n' + classification_report(y_test_eval, selected_pred, labels=all_labels,
       target_names=label_encoder.classes_, zero_division=0) + '\n```', '',
    '## Interpretation note',
    'Macro-F1 is used as the primary model-selection metric because the observed dataset is severely imbalanced. Accuracy, balanced accuracy, weighted-F1, full classwise reports, and confusion matrices are provided as supporting evidence.',
]
(OUT / 'project_summary.md').write_text('\n'.join(report_lines), encoding='utf-8')
print(f'\nSaved model artifact: {ROOT / "forest_cover_model.pkl"}')
print(f'Saved analysis files to: {OUT}')
