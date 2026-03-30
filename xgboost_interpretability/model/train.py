import os
import sys
import pickle

import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# Allow running as `python xgboost_interpretability/model/train.py` from project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from data.preprocess import load_adult_data, NUMERICAL_COLS


def train_xgboost_model():
    """Train XGBoost model on the Adult dataset and save all artefacts."""

    # 1. Load data (encoded but unscaled)
    X, y, df_original, encoder = load_adult_data()

    # 2. Split BEFORE scaling to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    df_train = df_original.loc[X_train.index].reset_index(drop=True)
    df_test  = df_original.loc[X_test.index].reset_index(drop=True)
    X_train  = X_train.reset_index(drop=True)
    X_test   = X_test.reset_index(drop=True)
    y_train  = y_train.reset_index(drop=True)
    y_test   = y_test.reset_index(drop=True)

    # 3. Fit scaler on training data only
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled  = X_test.copy()
    X_train_scaled[NUMERICAL_COLS] = scaler.fit_transform(X_train[NUMERICAL_COLS])
    X_test_scaled[NUMERICAL_COLS]  = scaler.transform(X_test[NUMERICAL_COLS])

    # 4. Build DMatrix
    feature_names = list(X_train_scaled.columns)
    dtrain = xgb.DMatrix(X_train_scaled, label=y_train, feature_names=feature_names)
    dtest  = xgb.DMatrix(X_test_scaled,  label=y_test,  feature_names=feature_names)

    # 5. Train
    params = {
        'objective':       'binary:logistic',
        'max_depth':        6,
        'eta':              0.1,
        'subsample':        0.8,
        'colsample_bytree': 0.8,
        'eval_metric':     'logloss',
        'seed':             42,
    }
    bst = xgb.train(
        params,
        dtrain,
        num_boost_round=100,
        evals=[(dtrain, 'train'), (dtest, 'test')],
        early_stopping_rounds=10,
        verbose_eval=False,
    )

    # 6. Evaluate
    y_pred_prob   = bst.predict(dtest)
    y_pred_binary = (y_pred_prob > 0.5).astype(int)
    accuracy      = accuracy_score(y_test, y_pred_binary)
    print(f'Test Accuracy: {accuracy:.4f}')
    print(classification_report(y_test, y_pred_binary))

    # 7. Save artefacts
    os.makedirs('model', exist_ok=True)

    bst.save_model('model/xgboost_model.json')

    with open('model/preprocessors.pkl', 'wb') as f:
        pickle.dump({
            'encoder':       encoder,
            'scaler':        scaler,
            'feature_names': feature_names,
            'numerical_cols':  NUMERICAL_COLS,
        }, f)

    with open('model/train_data.pkl', 'wb') as f:
        pickle.dump({
            'X_train_scaled': X_train_scaled,
            'X_test_scaled':  X_test_scaled,
            'y_train':        y_train,
            'y_test':         y_test,
            'df_train':       df_train,
            'df_test':        df_test,
        }, f)

    print('Artefacts saved to model/')
    return bst, X_train_scaled, X_test_scaled, y_train, y_test


if __name__ == '__main__':
    train_xgboost_model()
