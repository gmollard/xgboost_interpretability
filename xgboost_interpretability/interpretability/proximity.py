"""Proximity computation and path-based feature attribution for XGBoost models.

Core idea
---------
Two samples are "close" when XGBoost routes them to the *same leaf* across
many trees — they agreed on every split decision along the path.
The fraction of trees in which two samples share a leaf is their *proximity
score* (0 = completely different paths, 1 = identical path in every tree).

Feature attribution
-------------------
When a query and a training sample share a leaf in tree t, they agreed on
ALL splits along the root→leaf path in that tree.  The features used in
those splits are therefore the model's reason for treating the two samples
as similar.

``compute_feature_attribution`` counts, for each feature, how many trees
had that feature on the shared path, then normalises by the total number
of trees.  A score of 0.3 means "30 % of all trees used this feature on
the path that caused these two samples to be grouped together".
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import xgboost as xgb


# ---------------------------------------------------------------------------
# Leaf prediction
# ---------------------------------------------------------------------------

def predict_leaves(model: xgb.Booster, X_scaled) -> np.ndarray:
    """Return the leaf node ID reached by each sample in every tree.

    Parameters
    ----------
    model:    Trained XGBoost Booster.
    X_scaled: DataFrame or array, model-ready (scaled + encoded).

    Returns
    -------
    ndarray of shape (n_samples, n_trees), dtype int32.
    """
    dmatrix = xgb.DMatrix(X_scaled)
    return model.predict(dmatrix, pred_leaf=True).astype(np.int32)


# ---------------------------------------------------------------------------
# Proximity
# ---------------------------------------------------------------------------

def compute_proximity(query_leaves: np.ndarray, train_leaves: np.ndarray) -> np.ndarray:
    """Fraction of trees where the query and each training sample share a leaf.

    Parameters
    ----------
    query_leaves: shape (n_trees,) — leaf IDs for a single query sample.
    train_leaves: shape (n_train, n_trees) — leaf IDs for all training samples.

    Returns
    -------
    ndarray of shape (n_train,) with values in [0, 1].
    """
    return (train_leaves == query_leaves).mean(axis=1)


# ---------------------------------------------------------------------------
# Tree-path parsing
# ---------------------------------------------------------------------------

def build_leaf_feature_map(model: xgb.Booster) -> dict[tuple[int, int], list[str]]:
    """Parse every tree and map each leaf to the features on its root→leaf path.

    Returns
    -------
    dict mapping (tree_index, leaf_node_id) → list[feature_name]
    The list preserves the top-down order (root feature first).
    """
    leaf_features: dict[tuple[int, int], list[str]] = {}

    for tree_idx, tree_json in enumerate(model.get_dump(dump_format='json')):
        tree = json.loads(tree_json)

        def _traverse(node: dict, path: list[str]) -> None:
            node_id = node['nodeid']
            if 'children' not in node:          # leaf node
                leaf_features[(tree_idx, node_id)] = list(path)
            else:
                feature = node['split']
                for child in node['children']:
                    _traverse(child, path + [feature])

        _traverse(tree, [])

    return leaf_features


# ---------------------------------------------------------------------------
# Feature attribution
# ---------------------------------------------------------------------------

def compute_feature_attribution(
    query_leaves: np.ndarray,
    candidate_leaves: np.ndarray,
    leaf_feature_map: dict[tuple[int, int], list[str]],
) -> dict[str, float]:
    """Per-feature contribution to proximity between one query and one candidate.

    For every tree where both samples land in the same leaf the features used
    in that tree's path are credited.  The final score for each feature is:

        feature_score[f] = (# shared-leaf trees that had f on the path) / n_trees

    Parameters
    ----------
    query_leaves:     shape (n_trees,)
    candidate_leaves: shape (n_trees,)
    leaf_feature_map: output of ``build_leaf_feature_map``

    Returns
    -------
    dict  feature_name → attribution_score  (empty if proximity == 0)
    """
    n_trees = len(query_leaves)
    feature_counts: dict[str, int] = defaultdict(int)

    for tree_idx in range(n_trees):
        q_leaf = int(query_leaves[tree_idx])
        c_leaf = int(candidate_leaves[tree_idx])
        if q_leaf == c_leaf:
            for feat in leaf_feature_map.get((tree_idx, q_leaf), []):
                feature_counts[feat] += 1

    if not feature_counts:
        return {}

    return {feat: count / n_trees for feat, count in feature_counts.items()}


# ---------------------------------------------------------------------------
# Top-k similar samples
# ---------------------------------------------------------------------------

def get_top_similar(
    query_leaves: np.ndarray,
    train_leaves: np.ndarray,
    leaf_feature_map: dict[tuple[int, int], list[str]],
    top_k: int = 5,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]]]:
    """Return the top-k training samples most similar to the query.

    Parameters
    ----------
    query_leaves:     shape (n_trees,)
    train_leaves:     shape (n_train, n_trees)
    leaf_feature_map: output of ``build_leaf_feature_map``
    top_k:            number of similar samples to return

    Returns
    -------
    indices:       shape (top_k,)  — positions in the training set
    scores:        shape (top_k,)  — proximity scores (descending)
    attributions:  list of top_k dicts  feature → attribution_score
    """
    proximity   = compute_proximity(query_leaves, train_leaves)
    top_indices = np.argsort(proximity)[::-1][:top_k]

    attributions = [
        compute_feature_attribution(query_leaves, train_leaves[idx], leaf_feature_map)
        for idx in top_indices
    ]

    return top_indices, proximity[top_indices], attributions
