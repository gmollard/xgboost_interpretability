"""Streamlit app — XGBoost Proximity-Based Interpretability.

Run from the project root:
    streamlit run xgboost_interpretability/app/app.py

Train the model first (if model/ artefacts are absent):
    python xgboost_interpretability/model/train.py
"""

from __future__ import annotations

import os
import sys
import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import xgboost as xgb
from sklearn.manifold import TSNE

# Make the project root importable regardless of how Streamlit resolves paths
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from xgboost_interpretability.interpretability.proximity import (
    build_leaf_feature_map,
    get_top_similar,
    predict_leaves,
)

ARTEFACT_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'model')
INCOME_LABEL = {0: '<=50K', 1: '>50K'}


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------

@st.cache_resource
def load_resources():
    """Load model, preprocessors and training data once per session."""
    model = xgb.Booster()
    model.load_model(os.path.join(ARTEFACT_DIR, 'xgboost_model.json'))

    with open(os.path.join(ARTEFACT_DIR, 'preprocessors.pkl'), 'rb') as f:
        preprocessors = pickle.load(f)

    with open(os.path.join(ARTEFACT_DIR, 'train_data.pkl'), 'rb') as f:
        train_data = pickle.load(f)

    return model, preprocessors, train_data


@st.cache_resource
def get_train_leaves(_model, _X_train_scaled):
    """Pre-compute leaf IDs for the entire training set (expensive once)."""
    return predict_leaves(_model, _X_train_scaled)


@st.cache_resource
def get_leaf_map(_model):
    """Build the (tree, leaf) → path-features map (parses all tree JSON)."""
    return build_leaf_feature_map(_model)


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

def _income(val: int) -> str:
    return INCOME_LABEL[int(val)]


def _feature_comparison_table(
    query_row: pd.Series,
    candidate_row: pd.Series,
    attribution: dict[str, float],
    numerical_cols: list[str],
) -> pd.DataFrame:
    """Build the per-feature comparison DataFrame for one candidate."""
    features = [c for c in query_row.index if c != 'income']
    rows = []
    for feat in features:
        q_val   = query_row[feat]
        c_val   = candidate_row[feat]
        attr    = attribution.get(feat, 0.0)
        is_num  = feat in numerical_cols
        if is_num:
            match = '—'        # continuous values rarely match exactly
        else:
            match = '✓' if str(q_val) == str(c_val) else '✗'
        rows.append({
            'Feature':          feat,
            'Query':            q_val,
            'Similar sample':   c_val,
            'Match':            match,
            'Path contribution': attr,
        })

    df = pd.DataFrame(rows).sort_values('Path contribution', ascending=False)
    return df


def _style_comparison(df: pd.DataFrame) -> 'pd.io.formats.style.Styler':
    """Colour rows by path-contribution strength."""
    def row_bg(row):
        score = row['Path contribution']
        if score >= 0.10:
            return ['background-color: #c6efce'] * len(row)   # green — strong driver
        if score >= 0.03:
            return ['background-color: #ffeb9c'] * len(row)   # yellow — moderate
        return [''] * len(row)

    return (
        df.style
        .apply(row_bg, axis=1)
        .format({'Path contribution': '{:.3f}'})
        .hide(axis='index')
    )


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title='XGBoost Interpretability', layout='wide')
    st.title('XGBoost Proximity-Based Interpretability')
    st.caption(
        'Explain predictions by finding the most similar training samples '
        'using tree-leaf proximity, then tracing *which features* drove that similarity.'
    )

    # --- Load resources --------------------------------------------------
    try:
        model, preprocessors, train_data = load_resources()
    except FileNotFoundError:
        st.error(
            'Model artefacts not found.  '
            'Run `python xgboost_interpretability/model/train.py` first.'
        )
        st.stop()

    X_train_scaled = train_data['X_train_scaled']
    X_test_scaled  = train_data['X_test_scaled']
    y_train        = train_data['y_train']
    y_test         = train_data['y_test']
    df_train       = train_data['df_train']
    df_test        = train_data['df_test']
    numerical_cols = preprocessors['numerical_cols']

    train_leaves = get_train_leaves(model, X_train_scaled)
    leaf_map     = get_leaf_map(model)

    # --- Sidebar ---------------------------------------------------------
    st.sidebar.header('Settings')
    sample_idx = st.sidebar.number_input(
        'Test sample index', min_value=0, max_value=len(X_test_scaled) - 1,
        value=0, step=1,
    )
    top_k = st.sidebar.slider('Similar samples to show', 3, 10, 5)

    # --- Query sample ----------------------------------------------------
    query_scaled  = X_test_scaled.iloc[[sample_idx]]
    query_original = df_test.iloc[sample_idx]
    query_true    = int(y_test.iloc[sample_idx])

    dmatrix_query = xgb.DMatrix(query_scaled)
    query_prob    = float(model.predict(dmatrix_query)[0])
    query_pred    = int(query_prob > 0.5)

    st.header('Selected test sample')
    c1, c2, c3 = st.columns(3)
    c1.metric('Predicted',   _income(query_pred))
    c2.metric('Actual',      _income(query_true))
    c3.metric('Confidence',  f'{query_prob:.1%}',
              delta='correct' if query_pred == query_true else 'wrong',
              delta_color='normal' if query_pred == query_true else 'inverse')

    feature_cols = [c for c in query_original.index if c != 'income']
    st.dataframe(
        query_original[feature_cols].to_frame('Value').T,
        use_container_width=True,
    )

    # --- Compute proximity -----------------------------------------------
    query_leaves = predict_leaves(model, query_scaled)[0]   # (n_trees,)
    top_indices, top_scores, top_attributions = get_top_similar(
        query_leaves, train_leaves, leaf_map, top_k=top_k,
    )

    # --- Similar samples -------------------------------------------------
    st.header(f'Top {top_k} most similar training samples')
    st.markdown(
        '**Path contribution** measures how often each feature appeared on the '
        'shared root→leaf path across all trees.  '
        'Green rows are the primary drivers of similarity; yellow rows contribute moderately.'
    )

    for rank, (idx, score, attribution) in enumerate(
        zip(top_indices, top_scores, top_attributions)
    ):
        candidate_original = df_train.iloc[idx]
        candidate_true     = int(y_train.iloc[idx])

        # Predict candidate label
        dmatrix_cand  = xgb.DMatrix(X_train_scaled.iloc[[idx]])
        cand_prob     = float(model.predict(dmatrix_cand)[0])
        cand_pred     = int(cand_prob > 0.5)

        header = (
            f'#{rank + 1}  —  proximity {score:.3f}  |  '
            f'label: **{_income(candidate_true)}**  |  '
            f'predicted: {_income(cand_pred)} ({cand_prob:.1%})'
        )
        with st.expander(header, expanded=(rank == 0)):
            col_table, col_chart = st.columns([3, 2])

            comp_df = _feature_comparison_table(
                query_original, candidate_original, attribution, numerical_cols
            )

            with col_table:
                st.subheader('Feature comparison')
                st.markdown(
                    '_Sorted by path contribution. '
                    'Match column shows categorical equality (✓/✗); '
                    'numerical features are continuous so exact match is rare._'
                )
                st.dataframe(
                    _style_comparison(comp_df),
                    use_container_width=True,
                    height=420,
                )

            with col_chart:
                st.subheader('What drove this similarity?')
                if attribution:
                    top_attrs = sorted(attribution.items(), key=lambda x: x[1], reverse=True)[:10]
                    attr_df = pd.DataFrame(top_attrs, columns=['Feature', 'Path contribution'])
                    fig = px.bar(
                        attr_df, x='Path contribution', y='Feature',
                        orientation='h',
                        color='Path contribution',
                        color_continuous_scale='Greens',
                        range_color=[0, attr_df['Path contribution'].max()],
                        labels={'Path contribution': 'Contribution (fraction of trees)'},
                    )
                    fig.update_layout(
                        showlegend=False,
                        height=380,
                        margin=dict(l=0, r=0, t=10, b=0),
                        yaxis={'categoryorder': 'total ascending'},
                        coloraxis_showscale=False,
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info('No shared tree paths found (proximity ≈ 0).')

    # --- Feature importance ----------------------------------------------
    st.header('Model feature importance')
    importance = model.get_score(importance_type='gain')
    imp_df = (
        pd.DataFrame(importance.items(), columns=['Feature', 'Gain'])
        .sort_values('Gain', ascending=True)
        .tail(15)
    )
    fig_imp = px.bar(
        imp_df, x='Gain', y='Feature', orientation='h',
        title='Top-15 features by average gain',
        color='Gain', color_continuous_scale='Blues',
    )
    fig_imp.update_layout(height=420, coloraxis_showscale=False)
    st.plotly_chart(fig_imp, use_container_width=True)

    # --- t-SNE visualisation --------------------------------------------
    st.header('Proximity-based t-SNE')
    st.caption(
        'Projects a random subsample of training samples + the query into 2-D '
        'using pairwise proximity as the distance metric.'
    )
    n_tsne = st.slider('Subsample size', 100, 1000, 400, step=100)

    if st.button('Compute t-SNE'):
        with st.spinner('Computing pairwise proximity and running t-SNE…'):
            rng         = np.random.default_rng(0)
            sub_idx     = rng.choice(len(train_leaves), size=n_tsne, replace=False)
            sub_leaves  = train_leaves[sub_idx]                           # (n, n_trees)
            all_leaves  = np.vstack([sub_leaves, query_leaves[np.newaxis, :]])  # (n+1, n_trees)

            # Pairwise proximity → distance matrix
            prox = np.mean(
                all_leaves[:, np.newaxis, :] == all_leaves[np.newaxis, :, :],
                axis=2,
            )
            prox = (prox + prox.T) / 2          # enforce symmetry
            dist = 1.0 - prox
            np.fill_diagonal(dist, 0.0)

            tsne       = TSNE(n_components=2, metric='precomputed', random_state=42, perplexity=30)
            embeddings = tsne.fit_transform(dist)

            sub_labels = y_train.iloc[sub_idx].values
            labels = [_income(l) for l in sub_labels] + ['Query sample']
            symbols = ['circle'] * n_tsne + ['star']

            tsne_df = pd.DataFrame({
                'x':      embeddings[:, 0],
                'y':      embeddings[:, 1],
                'Label':  labels,
                'Symbol': symbols,
            })

            fig_tsne = px.scatter(
                tsne_df, x='x', y='y', color='Label', symbol='Symbol',
                color_discrete_map={
                    '<=50K':        '#ef553b',
                    '>50K':         '#636efa',
                    'Query sample': '#ffd700',
                },
                symbol_map={'circle': 'circle', 'star': 'star'},
                title='t-SNE of leaf-proximity embeddings',
                labels={'x': '', 'y': ''},
            )
            fig_tsne.update_traces(
                selector=dict(name='Query sample'),
                marker=dict(size=16, line=dict(width=2, color='black')),
            )
            fig_tsne.update_layout(height=500)
            st.plotly_chart(fig_tsne, use_container_width=True)


if __name__ == '__main__':
    main()
