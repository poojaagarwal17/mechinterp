#!/usr/bin/env python3
"""Pure-CPU measurements for motif localization across BPNet depth.

Three per-layer quantities (see motif_to_profile_depth_tracing_plan.md, narrowed
to the motif-localization-only scope):

  (A) decodability     -- linear-probe AUROC for motif-vs-scramble (presence) and
                          macro one-vs-rest AUROC for motif identity, each with a
                          label-permutation and a random-projection baseline;
  (B) channel spread   -- k-sparse probe curve over channels + k95 and the
                          participation ratio of the full channel probe;
  (C) spatial spread   -- presence AUROC at each position of the motif-aligned
                          window, and the above-baseline width in input bp.

No TensorFlow import: these run on cached activations in a light CPU env.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from motif_depth_tracing_core import participation_ratio

DEFAULT_CS = (0.01, 0.1, 1.0, 10.0)
SPARSE_KS = (1, 2, 4, 8, 16, 32, 64)


def _fit_logistic(z_train, y_train, c_value, seed):
    return LogisticRegression(C=c_value, max_iter=3000, class_weight="balanced",
                              random_state=seed).fit(z_train, y_train)


def binary_probe(x_train, y_train, x_val, y_val, x_test, y_test,
                 c_values=DEFAULT_CS, seed=0):
    """Standardize on train, tune C on validation AUROC, score once on test."""
    scaler = StandardScaler().fit(x_train)
    z_train, z_val, z_test = (scaler.transform(a) for a in (x_train, x_val, x_test))
    best, best_val, best_c = None, -np.inf, c_values[0]
    for c_value in c_values:
        clf = _fit_logistic(z_train, y_train, c_value, seed)
        score = (roc_auc_score(y_val, clf.predict_proba(z_val)[:, 1])
                 if len(np.unique(y_val)) > 1 else np.nan)
        if np.isfinite(score) and score > best_val:
            best, best_val, best_c = clf, score, c_value
    auroc = roc_auc_score(y_test, best.predict_proba(z_test)[:, 1])
    return dict(auroc=float(auroc), c=best_c, clf=best, scaler=scaler)


def identity_macro_auroc(x_train, y_train, x_val, y_val, x_test, y_test,
                         labels, c_values=DEFAULT_CS, seed=0):
    """Multiclass motif identity: macro one-vs-rest AUROC, C tuned on validation."""
    scaler = StandardScaler().fit(x_train)
    z_train, z_val, z_test = (scaler.transform(a) for a in (x_train, x_val, x_test))
    best, best_val = None, -np.inf
    for c_value in c_values:
        clf = LogisticRegression(C=c_value, max_iter=4000, class_weight="balanced",
                                 random_state=seed).fit(z_train, y_train)
        proba = clf.predict_proba(z_val)
        score = roc_auc_score(y_val, proba, multi_class="ovr", average="macro",
                              labels=labels)
        if score > best_val:
            best, best_val = clf, score
    proba = best.predict_proba(z_test)
    return float(roc_auc_score(y_test, proba, multi_class="ovr", average="macro",
                               labels=labels))


def probe_scores(fit, x):
    """Motif-ness score (positive-class probability) from a fitted detection probe."""
    return fit["clf"].predict_proba(fit["scaler"].transform(x))[:, 1]


def auroc_against(fit, x_positive, x_negative):
    """AUROC of a fitted probe separating a positive group from a negative group.

    Used to test how the cognate-vs-scramble detector generalizes to harder
    negatives (single-bp mutants, unrelated real motifs) it never saw in train.
    """
    if len(x_positive) == 0 or len(x_negative) == 0:
        return np.nan
    scores = np.concatenate([probe_scores(fit, x_positive), probe_scores(fit, x_negative)])
    labels = np.concatenate([np.ones(len(x_positive)), np.zeros(len(x_negative))])
    return float(roc_auc_score(labels, scores))


def permutation_auroc(x_train, y_train, x_val, y_val, x_test, y_test, seed=0):
    """Presence AUROC with train labels shuffled; expected ~0.5."""
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(y_train)
    return binary_probe(x_train, shuffled, x_val, y_val, x_test, y_test,
                        c_values=(1.0,), seed=seed)["auroc"]


def random_projection_auroc(x_train, y_train, x_val, y_val, x_test, y_test,
                            n_components, seed=0):
    """Presence AUROC after projecting features onto random Gaussian directions.

    Dimension-matched control: contrasts the top-k95 real channels against the
    same number of random channel mixtures.
    """
    rng = np.random.default_rng(seed)
    projection = rng.normal(size=(x_train.shape[1], max(1, int(n_components))))
    return binary_probe(x_train @ projection, y_train, x_val @ projection, y_val,
                        x_test @ projection, y_test, c_values=(1.0,), seed=seed)["auroc"]


def channel_relevance(x_train, y_train):
    """Per-channel standardized mean difference between motif and scramble."""
    positive = x_train[y_train == 1].mean(axis=0)
    negative = x_train[y_train == 0].mean(axis=0)
    return np.abs(positive - negative) / (x_train.std(axis=0) + 1e-8)


def sparse_probe_curve(x_train, y_train, x_val, y_val, x_test, y_test,
                       ks=SPARSE_KS, seed=0):
    """Top-k-channel presence AUROC (channels ranked by train relevance)."""
    order = np.argsort(-channel_relevance(x_train, y_train))
    curve = []
    for k in ks:
        if k > x_train.shape[1]:
            continue
        idx = order[:k]
        auroc = binary_probe(x_train[:, idx], y_train, x_val[:, idx], y_val,
                             x_test[:, idx], y_test, c_values=(1.0,), seed=seed)["auroc"]
        curve.append((int(k), float(auroc)))
    return curve, order


def k95_from_curve(curve, full_auroc):
    """Smallest k reaching 95% of the full-channel AUROC (above chance)."""
    target = 0.5 + 0.95 * max(full_auroc - 0.5, 0.0)
    for k, auroc in curve:
        if auroc >= target:
            return int(k)
    return int(curve[-1][0]) if curve else np.nan


def channel_participation_ratio(clf, scaler):
    """Participation ratio of the full channel probe's standardized coefficients."""
    coef = np.ravel(clf.coef_) / scaler.scale_ if scaler is not None else np.ravel(clf.coef_)
    return float(participation_ratio(np.abs(coef)))


def position_curve(local, is_motif, train, val, test, jump, center_index,
                   baseline=0.6, seed=0):
    """Presence AUROC at each window position; returns curve rows and spread (bp).

    ``local`` is (N, n_positions, n_channels); each position is probed from its
    own channel vector so spatial spreading is not averaged away.
    """
    rows, above = [], 0
    for position in range(local.shape[1]):
        features = local[:, position, :]
        auroc = binary_probe(features[train], is_motif[train], features[val],
                             is_motif[val], features[test], is_motif[test],
                             c_values=(1.0,), seed=seed)["auroc"]
        offset_bp = (position - center_index) * jump
        rows.append((int(position), float(offset_bp), float(auroc)))
        if auroc >= baseline:
            above += 1
    spread_bp = float(above * jump)
    peak = max((r[2] for r in rows), default=np.nan)
    return rows, spread_bp, float(peak)
