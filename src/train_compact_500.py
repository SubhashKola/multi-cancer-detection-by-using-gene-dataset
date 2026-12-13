
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'dataset' / 'data.csv'
LABELS = ROOT / 'dataset' / 'labels.csv'
MODELS = ROOT / 'models'
OUTPUTS = ROOT / 'results'
SEED = 42
N_GENES = 500


def load_data():
    if not DATA.is_file() or not LABELS.is_file():
        raise FileNotFoundError('Expected dataset/data.csv and dataset/labels.csv')
    x = pd.read_csv(DATA)
    y = pd.read_csv(LABELS)
    if 'Unnamed: 0' in x.columns:
        sample_ids = x.pop('Unnamed: 0').astype(str).reset_index(drop=True)
    else:
        sample_ids = None
    if 'Unnamed: 0' in y.columns:
        label_ids = y.pop('Unnamed: 0').astype(str).reset_index(drop=True)
        if sample_ids is not None and not sample_ids.equals(label_ids):
            raise ValueError('Sample IDs in data.csv and labels.csv are not aligned.')
    if 'Class' in y.columns:
        target = y['Class']
    elif y.shape[1] == 1:
        target = y.iloc[:, 0]
    else:
        raise ValueError('Cannot determine class column in labels.csv')
    if len(x) != len(target):
        raise ValueError('Data and labels have different sample counts.')
    if x.columns.duplicated().any():
        raise ValueError('Duplicate gene column names detected.')
    if x.shape[1] < N_GENES:
        raise ValueError('Original training data has fewer than 500 features.')
    x = x.apply(pd.to_numeric, errors='raise')
    if not np.isfinite(x.to_numpy(dtype=float)).all():
        raise ValueError('Training features include missing or infinite values.')
    return x, target.astype(str)


def main():
    x, y = load_data()
    print(f'Loaded {len(x)} samples, {x.shape[1]} gene features, classes: {sorted(y.unique())}')
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=SEED, stratify=y
    )
    # Holdout samples do NOT participate in gene selection.
    selector = SelectKBest(score_func=f_classif, k=N_GENES)
    selector.fit(x_train, y_train)
    selected_genes = x_train.columns[selector.get_support()].tolist()
    x_train_small = x_train.loc[:, selected_genes]
    x_test_small = x_test.loc[:, selected_genes]

    classifier = RandomForestClassifier(
        n_estimators=200, random_state=SEED, n_jobs=-1,
        class_weight=None
    )
    classifier.fit(x_train_small, y_train)
    predictions = classifier.predict(x_test_small)
    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average='macro')
    print(f'Compact model held-out accuracy: {accuracy:.4f}')
    print(f'Compact model held-out macro F1: {macro_f1:.4f}')
    print(classification_report(y_test, predictions, zero_division=0))

    MODELS.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    model_path = MODELS / 'random_forest_compact_500.pkl'
    metadata_path = MODELS / 'compact_500_metadata.json'
    joblib.dump(classifier, model_path)
    metadata = {
        'model_name': 'Random Forest Compact 500',
        'feature_names': selected_genes,
        'n_features': N_GENES,
        'classes': [str(v) for v in classifier.classes_],
        'selection_method': 'SelectKBest ANOVA f_classif fitted on training split only',
        'random_state': SEED,
        'test_accuracy': float(accuracy),
        'test_macro_f1': float(macro_f1),
        'note': 'Educational tumour-type classification only. No healthy controls or external validation.'
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')

    # Example input file for GUI testing; NOT an independent validation dataset.
    sample_path = OUTPUTS / 'compact_500_one_sample_example.csv'
    x_test_small.iloc[[0]].to_csv(sample_path, index=False)
    print('\nSaved model:', model_path)
    print('Saved metadata:', metadata_path)
    print('Saved one-row example:', sample_path)
    print('Reminder: test accuracy is based on the held-out test split; do not use')
    print('the example row as evidence of independent or clinical performance.')


if __name__ == '__main__':
    main()
