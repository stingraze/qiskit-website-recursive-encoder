"""qiskit-navigator2-ai-trainer.py

Uses ``qiskit-navigator2.py`` in a training loop to simulate different
traversal strategies and generate datasets for AI models that predict the
next N URLs in a browsing path.  All model implementations are self-contained
and rely only on the Python standard library (no external ML libraries).

Supported model types
---------------------
markov
    Markov-chain transition model over URL sequences.  Predicts the next
    URL(s) by looking up observed transition probabilities from the last
    *order* context URLs, with automatic prefix back-off.

knn_feature
    k-nearest-neighbours in feature space.  Given the current context
    window's feature centroid, finds the k nearest training samples and
    returns their target URLs weighted by inverse distance.

ngram_url
    N-gram language model over URL token sequences.  Builds conditional
    probability tables for sequences of length n with prefix back-off.

linear_scorer
    Simple linear ranking model.  Learns a weight vector w via perceptron-
    style averaged gradient updates so that ``dot(w, features(url))`` is
    highest for the correct next URL.

ensemble
    Combines predictions from all above models using configurable weighted
    reciprocal-rank fusion.

Usage examples
--------------
  python qiskit-navigator2-ai-trainer.py encoded_records.json
  python qiskit-navigator2-ai-trainer.py encoded_records.json \\
      --strategies random highest_links --num-runs-per-strategy 5 \\
      --models markov ngram_url --verbose 2
  python qiskit-navigator2-ai-trainer.py encoded_records.json \\
      --context-size 4 --prediction-horizon 3 --models ensemble \\
      --ensemble-weights 1.5 1.0 1.0 0.5 --output-dir ./my_output
"""

import argparse
import collections
import importlib.util
import json
import math
import os
import pathlib
import random
import sys
import time

# ---------------------------------------------------------------------------
# Import qiskit-navigator2 as a module
# The filename contains hyphens so we cannot use a normal import statement.
# ---------------------------------------------------------------------------

def _load_navigator2():
    """Load ``qiskit-navigator2.py`` as a Python module via importlib."""
    script_dir = pathlib.Path(__file__).parent.resolve()
    module_path = script_dir / "qiskit-navigator2.py"
    if not module_path.exists():
        sys.exit(f"Error: Cannot find qiskit-navigator2.py in {script_dir}")
    spec = importlib.util.spec_from_file_location("qiskit_navigator2", str(module_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_nav2 = _load_navigator2()

# Convenient aliases from navigator2
load_records          = _nav2.load_records
traverse              = _nav2.traverse
build_link_graph      = _nav2.build_link_graph
compute_dataset_stats = _nav2.compute_dataset_stats
cosine_similarity     = _nav2.cosine_similarity
ALL_STRATEGIES        = _nav2.ALL_STRATEGIES
FEATURE_NAMES         = _nav2.FEATURE_NAMES
IDX_NUM_LINKS         = _nav2.IDX_NUM_LINKS
IDX_TEXT_LENGTH       = _nav2.IDX_TEXT_LENGTH
IDX_NUM_HEADERS       = _nav2.IDX_NUM_HEADERS
IDX_NUM_IMAGES        = _nav2.IDX_NUM_IMAGES

ALL_MODEL_TYPES = ["markov", "knn_feature", "ngram_url", "linear_scorer", "ensemble"]

# Small constant added to denominators and distances to avoid division by zero.
_EPSILON = 1e-9

# Maximum number of negative URL candidates sampled per training step in
# LinearScorerModel when the full URL set is large.  Limits per-step cost to
# O(MAX_NEG_SAMPLES) while still providing a representative contrast set.
_MAX_NEG_SAMPLES = 200

# ---------------------------------------------------------------------------
# Reproducible seed derivation
# ---------------------------------------------------------------------------

def _derive_seed(master, *parts):
    """Return a deterministic non-negative integer seed.

    Parameters
    ----------
    master : int
        Master seed supplied by the user.
    parts : str
        Additional tags (strategy name, run index, …) to mix in.
    """
    h = master
    for item in parts:
        for ch in str(item):
            h = (h * 31 + ord(ch)) & 0x7FFFFFFF
    return h


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _safe_div(numerator, denominator, default=0.0):
    """Return numerator / denominator, or *default* when denominator is zero."""
    return numerator / denominator if denominator != 0 else default


def extract_record_fvec(record, stats, indeg, hop_distances, cfg):
    """Return a float list representing *record* under feature config *cfg*.

    Parameters
    ----------
    record        : single record dict (url, angles, features, feature_min,
                    feature_max)
    stats         : dict from ``compute_dataset_stats()``; may be None
    indeg         : ``{url: int}`` in-degree map; may be None
    hop_distances : ``{url: int}`` hop-distance from start; may be None
    cfg           : dict with keys:
                      use_angles           – bool
                      use_raw_features     – bool
                      use_graph_features   – bool
                      feature_normalization – 'none' | 'minmax' | 'zscore'

    Returns
    -------
    list of float
    """
    vector = []
    norm = cfg.get("feature_normalization", "minmax")

    if cfg.get("use_angles", True):
        vector.extend(record.get("angles", [0.0, 0.0, 0.0, 0.0]))

    if cfg.get("use_raw_features", True):
        features = record.get("features", [0.0] * 4)
        if norm == "minmax" and stats:
            maxv = [
                max(stats.get("max_links",   1), _EPSILON),
                max(stats.get("max_text",    1), _EPSILON),
                max(stats.get("max_headers", 1), _EPSILON),
                max(stats.get("max_images",  1), _EPSILON),
            ]
            vector.extend(_safe_div(v, m) for v, m in zip(features, maxv))
        elif norm == "zscore" and stats:
            means = [
                stats.get("mean_links",   0.0),
                stats.get("mean_text",    0.0),
                stats.get("mean_headers", 0.0),
                stats.get("mean_images",  0.0),
            ]
            stds = [
                max(stats.get("std_links",   _EPSILON), _EPSILON),
                max(stats.get("std_text",    _EPSILON), _EPSILON),
                max(stats.get("std_headers", _EPSILON), _EPSILON),
                max(stats.get("std_images",  _EPSILON), _EPSILON),
            ]
            vector.extend(
                _safe_div(v - m, s) for v, m, s in zip(features, means, stds)
            )
        else:
            vector.extend(features)

        feat_range = record.get("feature_max", 0) - record.get("feature_min", 0)
        if norm == "minmax" and stats:
            vector.append(
                _safe_div(feat_range, max(stats.get("max_range", 1), _EPSILON))
            )
        else:
            vector.append(feat_range)

    if (
        cfg.get("use_graph_features", False)
        and indeg is not None
        and hop_distances is not None
    ):
        url = record.get("url", "")
        max_hop = max(hop_distances.values()) if hop_distances else 1
        max_ind = max(indeg.values())         if indeg         else 1
        vector.append(
            _safe_div(hop_distances.get(url, max_hop), max(max_hop, 1))
        )
        vector.append(_safe_div(indeg.get(url, 0), max(max_ind, 1)))

    return vector


def context_fvec(window_records, stats, indeg, hop_distances, cfg):
    """Feature vector for a context window – element-wise mean over the window.

    Returns an empty list when *window_records* is empty or produces
    zero-dimensional vectors.
    """
    if not window_records:
        return []
    vecs = [
        extract_record_fvec(r, stats, indeg, hop_distances, cfg)
        for r in window_records
    ]
    if not vecs or not vecs[0]:
        return []
    dim = len(vecs[0])
    return [sum(v[i] for v in vecs) / len(vecs) for i in range(dim)]


# ---------------------------------------------------------------------------
# Training data generation
# ---------------------------------------------------------------------------

def generate_samples(records, args, stats, indeg, hop_distances, verbose=1):
    """Run traversals for each configured strategy and produce sliding-window samples.

    For each (strategy, run) combination, calls ``traverse()`` with a
    deterministically derived seed and randomised auxiliary parameters (step
    count, intuition mode, cluster count, weight vector for the weighted
    strategy).  Then creates samples from the resulting paths using a sliding
    window of width ``args.context_size + args.prediction_horizon``.

    Parameters
    ----------
    records        : list of record dicts (from ``load_records``)
    args           : parsed ``argparse.Namespace``
    stats          : dataset statistics from ``compute_dataset_stats``
    indeg          : in-degree map (may be None)
    hop_distances  : hop-distance map (may be None)
    verbose        : verbosity level (0=quiet, 1=summary, 2=detailed)

    Returns
    -------
    samples         : list of sample dicts with keys
                        context_records, target_urls, strategy, run_seed
    strategy_counts : ``Counter`` {strategy: num_samples}
    """
    total_records = len(records)
    eff_max = args.max_steps if args.max_steps > 0 else total_records
    eff_max = max(eff_max, args.min_steps)

    samples = []
    strategy_counts = collections.Counter()

    for strategy in args.strategies:
        for run_idx in range(args.num_runs_per_strategy):
            run_seed = _derive_seed(args.seed, strategy, run_idx)
            rng = random.Random(run_seed)
            steps = rng.randint(args.min_steps, eff_max)

            kw = dict(
                seed=run_seed,
                mode_override=rng.choice(["auto", "A", "B"]),
                mode_switch_interval=rng.randint(2, 6),
                num_clusters=rng.randint(2, 8),
            )
            if strategy == "weighted":
                kw["weights"] = [rng.uniform(-2.0, 2.0) for _ in range(4)]

            try:
                path, _extra = traverse(
                    records, strategy=strategy, steps=steps, **kw
                )
            except SystemExit:
                if verbose >= 2:
                    print(
                        f"  [warn] traverse({strategy!r}, run={run_idx}) "
                        "exited early – skipping"
                    )
                continue
            except Exception as exc:  # broad catch is intentional: navigator2
                # strategies may raise ValueError, RuntimeError, KeyError etc.
                # depending on data; we skip bad runs rather than abort the whole
                # training run.
                if verbose >= 2:
                    print(
                        f"  [warn] traverse({strategy!r}, run={run_idx}) "
                        f"raised {exc!r} – skipping"
                    )
                continue

            needed = args.context_size + args.prediction_horizon
            if len(path) < needed:
                continue

            # Sliding window over the traversal path
            for i in range(args.context_size, len(path) - args.prediction_horizon + 1):
                context = path[i - args.context_size : i]
                targets = [
                    path[i + j]["url"] for j in range(args.prediction_horizon)
                ]
                samples.append(
                    {
                        "context_records": context,
                        "target_urls": targets,
                        "strategy": strategy,
                        "run_seed": run_seed,
                    }
                )
                strategy_counts[strategy] += 1

        if verbose >= 2:
            print(
                f"  Strategy {strategy!r}: {strategy_counts[strategy]} samples so far"
            )

    if verbose >= 1:
        print(
            f"Generated {len(samples)} training samples "
            f"from {len(args.strategies)} strateg{'y' if len(args.strategies) == 1 else 'ies'}"
        )

    return samples, strategy_counts


# ---------------------------------------------------------------------------
# Model: Markov Chain
# ---------------------------------------------------------------------------

class MarkovModel:
    """Markov-chain transition model over URL sequences.

    Builds a table of observed ``state → next_url`` counts from training
    samples, where the state is the tuple of the last *order* visited URLs.
    Prediction uses automatic prefix back-off: if the full *order*-length
    state has never been seen, progressively shorter prefixes are tried.

    Parameters
    ----------
    order : int
        Length of the Markov state (number of context URLs used as the key).
    """

    def __init__(self, order=1):
        self.order = order
        # {state_tuple: {next_url: count}}
        self._counts = collections.defaultdict(
            lambda: collections.defaultdict(int)
        )
        self._probs = {}  # populated by fit()

    def fit(self, samples):
        """Build transition tables from *samples*.

        Parameters
        ----------
        samples : list of sample dicts
        """
        for s in samples:
            ctx_urls = [r["url"] for r in s["context_records"]]
            state = tuple(ctx_urls[-self.order :])
            for tgt in s["target_urls"]:
                self._counts[state][tgt] += 1

        for state, cnts in self._counts.items():
            tot = sum(cnts.values())
            self._probs[state] = {u: c / tot for u, c in cnts.items()}

    def predict(self, context_records, _all_urls, top_k=None):
        """Return ``[(url, score), …]`` sorted by descending probability.

        Falls back to shorter prefixes when the full state is unseen.

        Parameters
        ----------
        context_records : list of record dicts (context window)
        _all_urls       : unused; present for interface consistency
        top_k           : return at most this many candidates
        """
        ctx_urls = [r["url"] for r in context_records]
        for length in range(min(self.order, len(ctx_urls)), 0, -1):
            state = tuple(ctx_urls[-length:])
            probs = self._probs.get(state)
            if probs:
                ranked = sorted(probs.items(), key=lambda x: -x[1])
                return ranked[:top_k] if top_k else ranked
        return []

    def to_dict(self):
        """Return a JSON-serialisable representation of the model."""
        return {
            "model_type": "markov",
            "order": self.order,
            "transition_probs": {
                str(k): v for k, v in self._probs.items()
            },
        }


# ---------------------------------------------------------------------------
# Model: KNN Feature
# ---------------------------------------------------------------------------

class KNNFeatureModel:
    """k-nearest-neighbours model in feature space.

    Stores context feature vectors from training samples.  At prediction
    time, finds the *k* closest stored vectors and votes on the target URL
    weighted by inverse Euclidean distance.

    Parameters
    ----------
    k : int
        Number of neighbours.
    """

    def __init__(self, k=5):
        self.k = k
        self._store = []  # [(fvec, target_urls), …]

    def fit(self, samples, stats, indeg, hop_distances, cfg):
        """Compute and store context feature vectors for all training samples.

        Parameters
        ----------
        samples       : list of sample dicts
        stats         : dataset statistics dict
        indeg         : in-degree map (may be None)
        hop_distances : hop-distance map (may be None)
        cfg           : feature config dict
        """
        self._store = []
        for s in samples:
            fv = context_fvec(
                s["context_records"], stats, indeg, hop_distances, cfg
            )
            self._store.append((fv, s["target_urls"]))

    def predict(
        self,
        context_records,
        _all_urls,
        stats,
        indeg,
        hop_distances,
        cfg,
        top_k=None,
    ):
        """Return ``[(url, score), …]`` sorted by descending vote weight.

        Parameters
        ----------
        context_records : list of record dicts (context window)
        _all_urls       : unused
        stats           : dataset statistics dict
        indeg           : in-degree map (may be None)
        hop_distances   : hop-distance map (may be None)
        cfg             : feature config dict
        top_k           : return at most this many candidates
        """
        if not self._store:
            return []

        qv = context_fvec(context_records, stats, indeg, hop_distances, cfg)
        if not qv:
            return []

        dists = []
        for fv, tgt_urls in self._store:
            if len(fv) != len(qv):
                continue
            d = math.sqrt(sum((a - b) ** 2 for a, b in zip(qv, fv)))
            dists.append((d, tgt_urls))

        dists.sort(key=lambda x: x[0])

        url_score = collections.defaultdict(float)
        for d, tgt_urls in dists[: self.k]:
            weight = 1.0 / (d + _EPSILON)
            for u in tgt_urls:
                url_score[u] += weight

        ranked = sorted(url_score.items(), key=lambda x: -x[1])
        return ranked[:top_k] if top_k else ranked

    def to_dict(self):
        """Return a JSON-serialisable representation of the model."""
        return {
            "model_type": "knn_feature",
            "k": self.k,
            "store_size": len(self._store),
        }


# ---------------------------------------------------------------------------
# Model: N-gram URL
# ---------------------------------------------------------------------------

class NGramURLModel:
    """N-gram language model over URL token sequences.

    Treats each URL as a token.  Builds conditional probability tables for
    sequences of length *n*, using the last ``n - 1`` context URLs as the
    prefix, with automatic back-off to shorter prefixes when the full prefix
    is unseen.

    Parameters
    ----------
    n : int
        N-gram order.  ``n=1`` is a unigram (uniform prior over seen URLs);
        ``n=2`` is a bigram (last URL → next URL); etc.
    """

    def __init__(self, n=2):
        self.n = n
        # {prefix_tuple: {next_url: count}}
        self._counts = collections.defaultdict(
            lambda: collections.defaultdict(int)
        )
        self._probs = {}  # populated by fit()

    def fit(self, samples):
        """Build n-gram tables from *samples*.

        Parameters
        ----------
        samples : list of sample dicts
        """
        for s in samples:
            ctx_urls = [r["url"] for r in s["context_records"]]
            prefix = tuple(ctx_urls[-(self.n - 1) :]) if self.n > 1 else ()
            for tgt in s["target_urls"]:
                self._counts[prefix][tgt] += 1

        for prefix, cnts in self._counts.items():
            tot = sum(cnts.values())
            self._probs[prefix] = {u: c / tot for u, c in cnts.items()}

    def predict(self, context_records, _all_urls, top_k=None):
        """Return ``[(url, score), …]`` with automatic back-off.

        Parameters
        ----------
        context_records : list of record dicts (context window)
        _all_urls       : unused
        top_k           : return at most this many candidates
        """
        ctx_urls = [r["url"] for r in context_records]
        max_prefix_len = max(self.n - 1, 0)

        for length in range(min(max_prefix_len, len(ctx_urls)), -1, -1):
            prefix = tuple(ctx_urls[-length:]) if length > 0 else ()
            probs = self._probs.get(prefix)
            if probs:
                ranked = sorted(probs.items(), key=lambda x: -x[1])
                return ranked[:top_k] if top_k else ranked

        return []

    def to_dict(self):
        """Return a JSON-serialisable representation of the model."""
        return {
            "model_type": "ngram_url",
            "n": self.n,
            "num_prefixes": len(self._probs),
        }


# ---------------------------------------------------------------------------
# Model: Linear Scorer
# ---------------------------------------------------------------------------

class LinearScorerModel:
    """Linear ranking model trained with perceptron-style updates.

    Learns a weight vector ``w`` such that ``score(url) = dot(w, features(url))``
    is highest for the correct next URL.  Training performs averaged gradient
    updates: when the top-scored candidate is wrong, ``w`` is nudged toward the
    target URL's feature vector and away from the incorrectly predicted URL's
    feature vector.

    Parameters
    ----------
    learning_rate : float
        Step size for weight updates.
    epochs        : int
        Number of passes over the training data.
    """

    def __init__(self, learning_rate=0.01, epochs=50):
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = None
        self._url_fvecs = {}  # url → feature vector

    def fit(self, samples, all_records, stats, indeg, hop_distances, cfg, rng=None):
        """Train the weight vector.

        Parameters
        ----------
        samples     : list of training sample dicts
        all_records : full list of record dicts (used to build the URL→fvec table)
        stats       : dataset statistics dict
        indeg       : in-degree map (may be None)
        hop_distances : hop-distance map (may be None)
        cfg         : feature config dict
        rng         : ``random.Random`` instance for reproducible shuffling
        """
        # Build url → feature-vector lookup for every record
        self._url_fvecs = {}
        for rec in all_records:
            fv = extract_record_fvec(rec, stats, indeg, hop_distances, cfg)
            self._url_fvecs[rec["url"]] = fv

        if not self._url_fvecs:
            return

        sample_fv = next(iter(self._url_fvecs.values()))
        dim = len(sample_fv)
        if dim == 0:
            return

        self.weights = [0.0] * dim
        all_urls = list(self._url_fvecs.keys())

        if rng is None:
            rng = random.Random(0)

        for _epoch in range(self.epochs):
            shuffled = list(samples)
            rng.shuffle(shuffled)

            for s in shuffled:
                target_set = set(s["target_urls"])

                # Use a random subset of negatives to keep training tractable.
                # When the URL corpus exceeds _MAX_NEG_SAMPLES, we draw that many
                # random negatives and always include the gold positives so the
                # perceptron update remains valid.
                if len(all_urls) > _MAX_NEG_SAMPLES:
                    neg_cands = rng.sample(all_urls, _MAX_NEG_SAMPLES - 1)
                    positives = [
                        u for u in s["target_urls"] if u in self._url_fvecs
                    ]
                    cands = list(set(neg_cands) | set(positives))
                else:
                    cands = all_urls

                if not cands:
                    continue

                scored = [(u, self._score(u)) for u in cands]
                scored.sort(key=lambda x: -x[1])
                top_url = scored[0][0]

                if top_url not in target_set:
                    positives = [
                        u for u in s["target_urls"] if u in self._url_fvecs
                    ]
                    if not positives:
                        continue
                    pos_url = positives[0]
                    pos_fv = self._url_fvecs[pos_url]
                    neg_fv = self._url_fvecs.get(top_url, [0.0] * dim)
                    for i in range(dim):
                        self.weights[i] += self.lr * (pos_fv[i] - neg_fv[i])

    def _score(self, url):
        """Return the dot-product score for *url*."""
        fv = self._url_fvecs.get(url)
        if fv is None or self.weights is None:
            return 0.0
        return sum(w * f for w, f in zip(self.weights, fv))

    def predict(self, _context_records, all_urls, top_k=None):
        """Return ``[(url, score), …]`` for all known candidate URLs.

        Parameters
        ----------
        _context_records : unused (present for interface consistency)
        all_urls         : iterable of candidate URL strings
        top_k            : return at most this many candidates
        """
        scored = [
            (u, self._score(u)) for u in all_urls if u in self._url_fvecs
        ]
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k] if top_k else scored

    def to_dict(self):
        """Return a JSON-serialisable representation of the model."""
        return {
            "model_type": "linear_scorer",
            "learning_rate": self.lr,
            "epochs": self.epochs,
            "weights": self.weights,
        }


# ---------------------------------------------------------------------------
# Model: Ensemble
# ---------------------------------------------------------------------------

class EnsembleModel:
    """Combines sub-model predictions using weighted reciprocal-rank fusion.

    Each sub-model produces a ranked list of ``(url, score)`` pairs.  The
    ensemble assigns a fused score to each URL as the weighted sum of
    ``1 / (rank + 1)`` across models.

    Parameters
    ----------
    sub_models : dict  ``{name: model_instance}``
    weights    : dict  ``{name: float}``  (default: all 1.0)
    """

    def __init__(self, sub_models, weights=None):
        self.sub_models = sub_models
        self.weights = weights or {n: 1.0 for n in sub_models}

    def predict(
        self,
        context_records,
        all_urls,
        top_k=None,
        stats=None,
        indeg=None,
        hop_distances=None,
        cfg=None,
    ):
        """Fuse sub-model predictions and return a ranked URL list.

        Parameters
        ----------
        context_records : list of record dicts (context window)
        all_urls        : list of all candidate URL strings
        top_k           : return at most this many candidates
        stats           : passed through to feature-based models
        indeg           : passed through to feature-based models
        hop_distances   : passed through to feature-based models
        cfg             : feature config dict; passed through to feature-based models
        """
        url_scores = collections.defaultdict(float)

        for name, model in self.sub_models.items():
            w = self.weights.get(name, 1.0)
            if w == 0.0:
                continue

            if name == "knn_feature":
                ranked = model.predict(
                    context_records,
                    all_urls,
                    stats=stats,
                    indeg=indeg,
                    hop_distances=hop_distances,
                    cfg=cfg,
                )
            else:
                ranked = model.predict(context_records, all_urls)

            for rank, (url, _score) in enumerate(ranked):
                url_scores[url] += w / (rank + 1)

        fused = sorted(url_scores.items(), key=lambda x: -x[1])
        return fused[:top_k] if top_k else fused

    def to_dict(self):
        """Return a JSON-serialisable representation of the model."""
        return {
            "model_type": "ensemble",
            "weights": self.weights,
            "sub_models": list(self.sub_models.keys()),
        }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    model,
    test_samples,
    all_urls,
    prediction_horizon,
    model_name,
    stats=None,
    indeg=None,
    hop_distances=None,
    cfg=None,
):
    """Compute Hit@1, Hit@N, and MRR for *model* on *test_samples*.

    Metrics
    -------
    hit_at_1  : fraction of samples where top-1 prediction ∈ target set
    hit_at_n  : fraction of samples where any of the top-N predictions ∈ target set
    mrr       : mean reciprocal rank of the first correct prediction

    Parameters
    ----------
    model            : trained model instance
    test_samples     : list of sample dicts
    all_urls         : list of all candidate URL strings
    prediction_horizon : N for Hit@N
    model_name       : str (controls dispatch for feature-dependent models)
    stats, indeg, hop_distances, cfg : forwarded to feature-dependent models

    Returns
    -------
    dict with keys: hit_at_1, hit_at_n, mrr, num_samples
    """
    n_samples = len(test_samples)
    if n_samples == 0:
        return {"hit_at_1": 0.0, "hit_at_n": 0.0, "mrr": 0.0, "num_samples": 0}

    hit1 = 0
    hitn = 0
    rr_sum = 0.0

    for s in test_samples:
        context = s["context_records"]
        targets = set(s["target_urls"])

        if model_name == "knn_feature":
            ranked = model.predict(
                context,
                all_urls,
                stats=stats,
                indeg=indeg,
                hop_distances=hop_distances,
                cfg=cfg,
            )
        elif model_name == "ensemble":
            ranked = model.predict(
                context,
                all_urls,
                stats=stats,
                indeg=indeg,
                hop_distances=hop_distances,
                cfg=cfg,
            )
        else:
            ranked = model.predict(context, all_urls)

        predicted_urls = [u for u, _ in ranked]

        if predicted_urls and predicted_urls[0] in targets:
            hit1 += 1

        if any(u in targets for u in predicted_urls[:prediction_horizon]):
            hitn += 1

        for rank, url in enumerate(predicted_urls, start=1):
            if url in targets:
                rr_sum += 1.0 / rank
                break

    return {
        "hit_at_1": hit1 / n_samples,
        "hit_at_n": hitn / n_samples,
        "mrr": rr_sum / n_samples,
        "num_samples": n_samples,
    }


def evaluate_per_strategy(
    model,
    test_samples_by_strategy,
    all_urls,
    prediction_horizon,
    model_name,
    stats=None,
    indeg=None,
    hop_distances=None,
    cfg=None,
):
    """Evaluate *model* separately for each strategy's test samples.

    Returns
    -------
    dict  ``{strategy: metrics_dict}``
    """
    results = {}
    for strat, samples in test_samples_by_strategy.items():
        results[strat] = evaluate_model(
            model,
            samples,
            all_urls,
            prediction_horizon,
            model_name,
            stats=stats,
            indeg=indeg,
            hop_distances=hop_distances,
            cfg=cfg,
        )
    return results


# ---------------------------------------------------------------------------
# Training and evaluation orchestration
# ---------------------------------------------------------------------------

def train_and_evaluate(samples, all_records, args, stats, indeg, hop_distances, cfg):
    """Train all requested models, evaluate them, and return results.

    Parameters
    ----------
    samples     : list of all generated sample dicts (already shuffled)
    all_records : full list of record dicts from the JSON file
    args        : parsed ``argparse.Namespace``
    stats       : dataset statistics dict
    indeg       : in-degree map (may be None)
    hop_distances : hop-distance map (may be None)
    cfg         : feature configuration dict

    Returns
    -------
    results      : dict  ``{model_name: {metrics, per_strategy_metrics,
                              train_time_s, model}}``
    train_samples : list of training sample dicts
    test_samples  : list of test sample dicts
    """
    n_total = len(samples)
    n_train = max(1, int(n_total * args.train_test_split))
    train_samples = samples[:n_train]
    test_samples = samples[n_train:]

    all_urls = [r["url"] for r in all_records]

    test_by_strategy = collections.defaultdict(list)
    for s in test_samples:
        test_by_strategy[s["strategy"]].append(s)

    results = {}

    # ---- train individual models ----
    for model_name in args.models:
        if model_name == "ensemble":
            continue  # built after individual models

        t0 = time.time()
        if args.verbose >= 1:
            print(f"\n[{model_name}] Training …")

        if model_name == "markov":
            model = MarkovModel(order=args.markov_order)
            model.fit(train_samples)

        elif model_name == "knn_feature":
            model = KNNFeatureModel(k=args.knn_k)
            model.fit(train_samples, stats, indeg, hop_distances, cfg)

        elif model_name == "ngram_url":
            model = NGramURLModel(n=args.ngram_n)
            model.fit(train_samples)

        elif model_name == "linear_scorer":
            model = LinearScorerModel(
                learning_rate=args.linear_lr, epochs=args.linear_epochs
            )
            model.fit(
                train_samples,
                all_records,
                stats,
                indeg,
                hop_distances,
                cfg,
                rng=random.Random(_derive_seed(args.seed, "linear")),
            )

        else:
            if args.verbose >= 1:
                print(f"  Unknown model type {model_name!r} – skipping.")
            continue

        t1 = time.time()
        if args.verbose >= 1:
            print(f"  Training done in {t1 - t0:.2f}s — evaluating …")

        metrics = evaluate_model(
            model,
            test_samples,
            all_urls,
            args.prediction_horizon,
            model_name,
            stats=stats,
            indeg=indeg,
            hop_distances=hop_distances,
            cfg=cfg,
        )
        per_strat = evaluate_per_strategy(
            model,
            test_by_strategy,
            all_urls,
            args.prediction_horizon,
            model_name,
            stats=stats,
            indeg=indeg,
            hop_distances=hop_distances,
            cfg=cfg,
        )

        results[model_name] = {
            "metrics": metrics,
            "per_strategy_metrics": per_strat,
            "train_time_s": round(t1 - t0, 3),
            "model": model,
        }

        if args.verbose >= 1:
            m = metrics
            print(
                f"  Hit@1={m['hit_at_1']:.3f}  "
                f"Hit@{args.prediction_horizon}={m['hit_at_n']:.3f}  "
                f"MRR={m['mrr']:.3f}  "
                f"(n_test={m['num_samples']})"
            )

    # ---- build ensemble if requested ----
    if "ensemble" in args.models:
        sub = {
            n: results[n]["model"]
            for n in ["markov", "knn_feature", "ngram_url", "linear_scorer"]
            if n in results
        }
        if sub:
            ew_names = ["markov", "knn_feature", "ngram_url", "linear_scorer"]
            ew_dict = {
                n: args.ensemble_weights[i]
                for i, n in enumerate(ew_names)
                if n in sub
            }
            ens = EnsembleModel(sub, weights=ew_dict)

            t0 = time.time()
            metrics = evaluate_model(
                ens,
                test_samples,
                all_urls,
                args.prediction_horizon,
                "ensemble",
                stats=stats,
                indeg=indeg,
                hop_distances=hop_distances,
                cfg=cfg,
            )
            per_strat = evaluate_per_strategy(
                ens,
                test_by_strategy,
                all_urls,
                args.prediction_horizon,
                "ensemble",
                stats=stats,
                indeg=indeg,
                hop_distances=hop_distances,
                cfg=cfg,
            )
            t1 = time.time()

            results["ensemble"] = {
                "metrics": metrics,
                "per_strategy_metrics": per_strat,
                "train_time_s": round(t1 - t0, 3),
                "model": ens,
            }

            if args.verbose >= 1:
                m = metrics
                print(
                    f"\n[ensemble] "
                    f"Hit@1={m['hit_at_1']:.3f}  "
                    f"Hit@{args.prediction_horizon}={m['hit_at_n']:.3f}  "
                    f"MRR={m['mrr']:.3f}  "
                    f"(n_test={m['num_samples']})"
                )
        elif args.verbose >= 1:
            print(
                "\n[ensemble] No sub-models available – ensemble skipped.  "
                "Include at least one of markov/knn_feature/ngram_url/linear_scorer."
            )

    return results, train_samples, test_samples


# ---------------------------------------------------------------------------
# Summary and output helpers
# ---------------------------------------------------------------------------

def best_strategy_name(strategy_counts, results):
    """Return the strategy that produced the most useful training data.

    'Most useful' is defined as the highest average MRR across all models'
    per-strategy evaluation.  Falls back to whichever strategy contributed
    the most samples when no per-strategy metrics are available.

    Parameters
    ----------
    strategy_counts : Counter  ``{strategy: num_samples}``
    results         : results dict from ``train_and_evaluate``
    """
    strat_mrr = collections.defaultdict(list)
    for res in results.values():
        for strat, m in res.get("per_strategy_metrics", {}).items():
            strat_mrr[strat].append(m["mrr"])

    if strat_mrr:
        avg_mrr = {s: sum(v) / len(v) for s, v in strat_mrr.items()}
        return max(avg_mrr, key=avg_mrr.get)

    if strategy_counts:
        return max(strategy_counts, key=strategy_counts.get)

    return "unknown"


def print_summary(results, strategy_counts, args, best_strat):
    """Print a human-readable training summary to stdout."""
    print("\n" + "=" * 64)
    print("  QISKIT NAVIGATOR2 AI TRAINER — SUMMARY")
    print("=" * 64)
    print(f"  Input file        : {args.input_json}")
    print(f"  Strategies        : {', '.join(args.strategies)}")
    print(f"  Runs / strategy   : {args.num_runs_per_strategy}")
    print(f"  Models            : {', '.join(args.models)}")
    print(f"  Context size      : {args.context_size}")
    print(f"  Prediction horizon: {args.prediction_horizon}")
    print(f"  Train/test split  : {args.train_test_split}")
    print(f"  Seed              : {args.seed}")

    total = sum(strategy_counts.values())
    print(f"\n  Total samples generated: {total}")
    print("  Samples per strategy:")
    for strat in sorted(strategy_counts):
        print(f"    {strat:<32} {strategy_counts[strat]}")

    print(f"\n  Most useful strategy: {best_strat}")

    if results:
        print(f"\n  Model performance on test split:")
        header_line = (
            f"    {'Model':<16} {'Hit@1':>7} "
            f"{'Hit@' + str(args.prediction_horizon):>7} "
            f"{'MRR':>7} {'Test N':>8}"
        )
        print(header_line)
        print("    " + "-" * (len(header_line) - 4))
        for name, res in results.items():
            m = res["metrics"]
            print(
                f"    {name:<16} {m['hit_at_1']:>7.3f} "
                f"{m['hit_at_n']:>7.3f} "
                f"{m['mrr']:>7.3f} "
                f"{m['num_samples']:>8}"
            )
    print("=" * 64)


def save_outputs(results, samples, strategy_counts, best_strat, args):
    """Write results, optional training data, and optional model files.

    Creates ``args.output_dir`` if it does not exist.

    Parameters
    ----------
    results         : results dict from ``train_and_evaluate``
    samples         : full list of generated sample dicts
    strategy_counts : Counter  ``{strategy: num_samples}``
    best_strat      : name of the most useful strategy
    args            : parsed ``argparse.Namespace``
    """
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build serialisable report
    report = {
        "input_json": str(args.input_json),
        "strategies": list(args.strategies),
        "num_runs_per_strategy": args.num_runs_per_strategy,
        "context_size": args.context_size,
        "prediction_horizon": args.prediction_horizon,
        "train_test_split": args.train_test_split,
        "seed": args.seed,
        "total_samples": sum(strategy_counts.values()),
        "strategy_counts": dict(strategy_counts),
        "best_strategy": best_strat,
        "models": {},
    }
    for name, res in results.items():
        report["models"][name] = {
            "metrics": res["metrics"],
            "per_strategy_metrics": res.get("per_strategy_metrics", {}),
            "train_time_s": res.get("train_time_s", 0.0),
        }

    report_path = out_dir / "training_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    if args.verbose >= 1:
        print(f"\n  Report saved → {report_path}")

    # Optional: save raw training samples (URLs only, not full record dicts)
    if args.save_training_data and samples:
        td_path = out_dir / "training_samples.json"
        serialisable = [
            {
                "context_urls": [r["url"] for r in s["context_records"]],
                "target_urls": s["target_urls"],
                "strategy": s["strategy"],
                "run_seed": s["run_seed"],
            }
            for s in samples
        ]
        with open(td_path, "w", encoding="utf-8") as fh:
            json.dump(serialisable, fh, indent=2)
        if args.verbose >= 1:
            print(f"  Training data saved → {td_path}")

    # Optional: save model parameters
    if args.save_models:
        for name, res in results.items():
            model = res.get("model")
            if model is None:
                continue
            model_path = out_dir / f"model_{name}.json"
            with open(model_path, "w", encoding="utf-8") as fh:
                json.dump(model.to_dict(), fh, indent=2)
            if args.verbose >= 1:
                print(f"  Model {name!r} saved → {model_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _str2bool(v):
    """Parse 'true'/'false'/'1'/'0' as Python booleans for argparse."""
    if isinstance(v, bool):
        return v
    if v.lower() in ("true", "1", "yes"):
        return True
    if v.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got: {v!r}")


def build_argument_parser():
    """Return the argument parser for the AI trainer CLI."""
    parser = argparse.ArgumentParser(
        prog="qiskit-navigator2-ai-trainer",
        description=(
            "Generates AI training data from qiskit-navigator2 traversals "
            "and trains URL-prediction models."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "input_json",
        help="Path to encoded JSON from qiskit-website-recursive-encoder2.py",
    )

    # ---- Training data generation ----
    tg = parser.add_argument_group("Training data generation")
    tg.add_argument(
        "--strategies",
        nargs="+",
        choices=sorted(ALL_STRATEGIES),
        default=sorted(ALL_STRATEGIES),
        metavar="STRATEGY",
        help=(
            "Traversal strategies to use for generating training paths "
            "(default: all strategies). "
            "Choices: " + ", ".join(sorted(ALL_STRATEGIES))
        ),
    )
    tg.add_argument(
        "--num-runs-per-strategy",
        type=int,
        default=10,
        help="Number of traversal runs per strategy",
    )
    tg.add_argument(
        "--min-steps",
        type=int,
        default=5,
        help="Minimum steps per traversal run",
    )
    tg.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Maximum steps per traversal run (0 = use all records)",
    )
    tg.add_argument(
        "--context-size",
        type=int,
        default=3,
        help="Number of past visited records used as context",
    )
    tg.add_argument(
        "--prediction-horizon",
        type=int,
        default=1,
        help="Number of future URLs to predict",
    )
    tg.add_argument(
        "--train-test-split",
        type=float,
        default=0.8,
        help="Fraction of samples used for training (remainder is test)",
    )
    tg.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Master random seed; all run seeds are derived from this",
    )

    # ---- Model parameters ----
    mp = parser.add_argument_group("Model parameters")
    mp.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODEL_TYPES,
        default=ALL_MODEL_TYPES,
        help="Which model types to train",
    )
    mp.add_argument(
        "--markov-order",
        type=int,
        default=1,
        help="Order of the Markov chain",
    )
    mp.add_argument(
        "--knn-k",
        type=int,
        default=5,
        help="Number of neighbours for knn_feature",
    )
    mp.add_argument(
        "--ngram-n",
        type=int,
        default=2,
        help="N-gram size for ngram_url",
    )
    mp.add_argument(
        "--linear-epochs",
        type=int,
        default=50,
        help="Training epochs for linear_scorer",
    )
    mp.add_argument(
        "--linear-lr",
        type=float,
        default=0.01,
        help="Learning rate for linear_scorer",
    )
    mp.add_argument(
        "--ensemble-weights",
        nargs=4,
        type=float,
        default=[1.0, 1.0, 1.0, 1.0],
        metavar=("W_MARKOV", "W_KNN", "W_NGRAM", "W_LINEAR"),
        help=(
            "Weights for ensemble reciprocal-rank fusion "
            "(markov knn_feature ngram_url linear_scorer)"
        ),
    )

    # ---- Feature engineering ----
    fe = parser.add_argument_group("Feature engineering")
    fe.add_argument(
        "--use-angles",
        type=_str2bool,
        default=True,
        metavar="BOOL",
        help="Include quantum-angle features in feature vectors",
    )
    fe.add_argument(
        "--use-raw-features",
        type=_str2bool,
        default=True,
        metavar="BOOL",
        help="Include raw page features (links, text, headers, images) in vectors",
    )
    fe.add_argument(
        "--use-graph-features",
        type=_str2bool,
        default=False,
        metavar="BOOL",
        help="Include graph-derived features (hop distance, in-degree)",
    )
    fe.add_argument(
        "--feature-normalization",
        choices=["none", "minmax", "zscore"],
        default="minmax",
        help="Feature normalization method",
    )

    # ---- Output ----
    op = parser.add_argument_group("Output")
    op.add_argument(
        "--output-dir",
        default="./ai_trainer_output",
        help="Directory to save trained models and results",
    )
    op.add_argument(
        "--save-training-data",
        action="store_true",
        default=False,
        help="Save generated training samples to a JSON file",
    )
    op.add_argument(
        "--save-models",
        type=_str2bool,
        default=True,
        metavar="BOOL",
        help="Save trained model parameters to JSON files",
    )
    op.add_argument(
        "--verbose",
        type=int,
        choices=[0, 1, 2],
        default=1,
        help="Verbosity level: 0=quiet, 1=summary, 2=detailed",
    )

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    """Parse CLI arguments, run the training pipeline, and save outputs."""
    parser = build_argument_parser()
    args = parser.parse_args()

    # Validate arguments
    if args.min_steps < 1:
        parser.error("--min-steps must be at least 1.")
    if args.context_size < 1:
        parser.error("--context-size must be at least 1.")
    if args.prediction_horizon < 1:
        parser.error("--prediction-horizon must be at least 1.")
    if not (0.0 < args.train_test_split < 1.0):
        parser.error("--train-test-split must be strictly between 0 and 1.")
    if args.markov_order < 1:
        parser.error("--markov-order must be at least 1.")
    if args.knn_k < 1:
        parser.error("--knn-k must be at least 1.")
    if args.ngram_n < 1:
        parser.error("--ngram-n must be at least 1.")
    if args.linear_epochs < 1:
        parser.error("--linear-epochs must be at least 1.")

    t_start = time.time()

    # Load records
    records = load_records(args.input_json)
    if args.verbose >= 1:
        print(f"Loaded {len(records)} records from {args.input_json}")

    # Pre-compute dataset statistics
    stats = compute_dataset_stats(records)

    # Optionally build the link graph for graph-derived features
    indeg = None
    hop_distances = None
    if args.use_graph_features:
        adj, indeg = build_link_graph(records)
        hop_distances = _nav2.compute_hop_distances(records, adj)
        if args.verbose >= 1:
            print("Link graph built; hop distances computed.")

    cfg = {
        "use_angles": args.use_angles,
        "use_raw_features": args.use_raw_features,
        "use_graph_features": args.use_graph_features,
        "feature_normalization": args.feature_normalization,
    }

    # Generate training samples via traversal
    if args.verbose >= 1:
        print("\nGenerating traversal samples …")
    samples, strategy_counts = generate_samples(
        records, args, stats, indeg, hop_distances, verbose=args.verbose
    )

    if not samples:
        sys.exit(
            "Error: No training samples were generated.  "
            "Try increasing --num-runs-per-strategy or --max-steps, "
            "or reducing --context-size / --prediction-horizon."
        )

    # Shuffle with master seed before splitting
    random.Random(args.seed).shuffle(samples)

    # Train and evaluate models
    if args.verbose >= 1:
        print("\nTraining models …")

    results, _train, _test = train_and_evaluate(
        samples, records, args, stats, indeg, hop_distances, cfg
    )

    if not results:
        sys.exit("Error: No models were trained successfully.")

    # Determine which strategy was most useful
    best_strat = best_strategy_name(strategy_counts, results)

    # Print summary
    if args.verbose >= 1:
        print_summary(results, strategy_counts, args, best_strat)

    # Save outputs
    save_outputs(results, samples, strategy_counts, best_strat, args)

    t_end = time.time()
    if args.verbose >= 1:
        print(f"\n  Total elapsed: {t_end - t_start:.1f}s\n")


if __name__ == "__main__":
    main()
