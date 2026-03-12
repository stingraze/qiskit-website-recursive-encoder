"""qiskit-navigator2-ai-predictor.py

Inference/prediction companion to ``qiskit-navigator2-ai-trainer.py``.
Loads trained model JSON files (produced by the trainer) together with the
encoded-records JSON, and classifies a given set of input URLs into **ten
semantic archetypes**.  Model-based next-URL predictions are also produced for
each input URL.

Archetype definitions
---------------------
Hub Page
    High outgoing links (≥ 75th percentile) AND high in-degree in the link
    graph.  Navigation-heavy gateway pages.

Authority Page
    High in-degree (top quartile) but moderate/low outgoing links.
    Content-rich destinations that many pages point to.

Content-Rich Page
    High ``text_length`` (≥ 75th percentile) AND high ``num_headers``
    (≥ median).  Long-form informational pages.

Visual Page
    High ``num_images`` (≥ 75th percentile).  Image/media-heavy pages.

Minimal/Leaf Page
    Low ``num_links`` (≤ 25th percentile) AND low ``text_length``
    (≤ 25th percentile).  Sparse endpoints such as error pages or stubs.

High-Complexity Page
    High ``feature_max – feature_min`` spread (≥ 75th percentile of ranges).
    Pages with diverse feature distributions.

Viral/Trending Candidate
    Predicted as a frequent next URL by ≥ 3 of the 4 base models across
    multiple context windows.  Pages the AI consistently expects users to
    visit next.

Quantum-Outlier Page
    Low average cosine similarity of the page's 4D angle vector compared to
    all other pages (bottom 25th percentile).  Unique quantum encoding
    signature.

Gateway Page
    High ``num_links / text_length`` ratio (top quartile).  Navigation-oriented
    pages with minimal content per outgoing link.

Deep Page
    High hop-distance from the start URL via BFS (≥ 75th percentile).
    Deeply nested content.

Usage examples
--------------
  python qiskit-navigator2-ai-predictor.py encoded_records.json --all
  python qiskit-navigator2-ai-predictor.py encoded_records.json \\
      --urls https://example.com/docs https://example.com/api
  python qiskit-navigator2-ai-predictor.py encoded_records.json \\
      --url-file my_urls.txt --top-k 3 --output-json results.json
  python qiskit-navigator2-ai-predictor.py encoded_records.json \\
      --interactive --model-dir ./ai_trainer_output --verbose 1
  python qiskit-navigator2-ai-predictor.py encoded_records.json \\
      --all --use-graph-features true --feature-normalization zscore
"""

import argparse
import ast
import collections
import importlib.util
import json
import math
import pathlib
import random
import sys
import types

# ---------------------------------------------------------------------------
# Dynamic imports of hyphenated-name sibling modules
# ---------------------------------------------------------------------------

def _load_module(filename, module_name):
    """Load a Python source file by filename using importlib.

    Parameters
    ----------
    filename    : str  name of the ``.py`` file (may contain hyphens)
    module_name : str  synthetic module name to register in sys.modules

    Returns
    -------
    module object
    """
    script_dir = pathlib.Path(__file__).parent.resolve()
    module_path = script_dir / filename
    if not module_path.exists():
        sys.exit(f"Error: Cannot find {filename} in {script_dir}")
    spec = importlib.util.spec_from_file_location(module_name, str(module_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_nav2 = _load_module("qiskit-navigator2.py", "qiskit_navigator2")
_trainer = _load_module("qiskit-navigator2-ai-trainer.py", "qiskit_navigator2_ai_trainer")

# Aliases from navigator2
load_records = _nav2.load_records
build_link_graph = _nav2.build_link_graph
compute_dataset_stats = _nav2.compute_dataset_stats
compute_hop_distances = _nav2.compute_hop_distances
cosine_similarity = _nav2.cosine_similarity
ALL_STRATEGIES = _nav2.ALL_STRATEGIES
FEATURE_NAMES = _nav2.FEATURE_NAMES
IDX_NUM_LINKS = _nav2.IDX_NUM_LINKS
IDX_TEXT_LENGTH = _nav2.IDX_TEXT_LENGTH
IDX_NUM_HEADERS = _nav2.IDX_NUM_HEADERS
IDX_NUM_IMAGES = _nav2.IDX_NUM_IMAGES

# Aliases from trainer
extract_record_fvec = _trainer.extract_record_fvec
context_fvec = _trainer.context_fvec
MarkovModel = _trainer.MarkovModel
KNNFeatureModel = _trainer.KNNFeatureModel
NGramURLModel = _trainer.NGramURLModel
LinearScorerModel = _trainer.LinearScorerModel
EnsembleModel = _trainer.EnsembleModel
generate_samples = _trainer.generate_samples
_derive_seed = _trainer._derive_seed
_EPSILON = _trainer._EPSILON

# Archetype names (canonical order used throughout the module)
ARCHETYPE_NAMES = [
    "Hub Page",
    "Authority Page",
    "Content-Rich Page",
    "Visual Page",
    "Minimal/Leaf Page",
    "High-Complexity Page",
    "Viral/Trending",
    "Quantum-Outlier",
    "Gateway Page",
    "Deep Page",
]

# ---------------------------------------------------------------------------
# Percentile helper (duplicated locally so the module is self-contained even
# if the navigator2 module's private _percentile is ever refactored away)
# ---------------------------------------------------------------------------

def _percentile(values, pct):
    """Return the *pct*-th percentile (0–100) of *values*."""
    if not values:
        return 0.0
    s = sorted(values)
    idx = (pct / 100.0) * (len(s) - 1)
    lo, hi = int(idx), min(int(idx) + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def _safe_div(numerator, denominator, default=0.0):
    """Return numerator / denominator, or *default* when denominator is zero."""
    return numerator / denominator if denominator != 0 else default


# ---------------------------------------------------------------------------
# Threshold computation
# ---------------------------------------------------------------------------

def compute_thresholds(records, stats, indeg, hop_distances):
    """Pre-compute percentile thresholds for all archetype criteria.

    Parameters
    ----------
    records       : list of record dicts
    stats         : dict from ``compute_dataset_stats()``
    indeg         : dict ``{url: int}`` in-degree map
    hop_distances : dict ``{url: int}``

    Returns
    -------
    dict with threshold values keyed by descriptive name
    """
    links_list = [r["features"][IDX_NUM_LINKS] for r in records]
    text_list = [r["features"][IDX_TEXT_LENGTH] for r in records]
    headers_list = [r["features"][IDX_NUM_HEADERS] for r in records]
    images_list = [r["features"][IDX_NUM_IMAGES] for r in records]
    ranges_list = [r["feature_max"] - r["feature_min"] for r in records]
    indeg_list = list(indeg.values()) if indeg else [0]
    hop_list = list(hop_distances.values()) if hop_distances else [0]
    gateway_ratios = [
        _safe_div(r["features"][IDX_NUM_LINKS], r["features"][IDX_TEXT_LENGTH])
        for r in records
    ]

    return {
        "p25_links": _percentile(links_list, 25),
        "p75_links": _percentile(links_list, 75),
        "p25_text": _percentile(text_list, 25),
        "p75_text": _percentile(text_list, 75),
        "p50_headers": _percentile(headers_list, 50),
        "p75_images": _percentile(images_list, 75),
        "p75_ranges": _percentile(ranges_list, 75),
        "p75_indeg": _percentile(indeg_list, 75),
        "p75_hops": _percentile(hop_list, 75),
        "p75_gateway": _percentile(gateway_ratios, 75),
        # raw per-URL gateway ratios so we can score a specific URL
        "_gateway_ratios": {
            r["url"]: _safe_div(
                r["features"][IDX_NUM_LINKS], r["features"][IDX_TEXT_LENGTH]
            )
            for r in records
        },
    }


# ---------------------------------------------------------------------------
# Model loading / reconstruction
# ---------------------------------------------------------------------------

def _rebuild_markov(model_dict):
    """Reconstruct a ``MarkovModel`` from its serialised dict.

    Parameters
    ----------
    model_dict : dict loaded from ``model_markov.json``

    Returns
    -------
    MarkovModel instance with ``_probs`` populated
    """
    model = MarkovModel(order=model_dict.get("order", 1))
    raw_probs = model_dict.get("transition_probs", {})
    # Keys were stored as ``str(tuple)`` – parse them back.
    for k_str, v in raw_probs.items():
        # Safely evaluate the tuple string representation.
        # The keys look like "('url1', 'url2')" or "('url1',)"
        try:
            # Strip outer parens / quotes carefully using ast.literal_eval
            key_tuple = ast.literal_eval(k_str)
        except Exception:
            # Fallback: single URL stored without tuple wrapper
            key_tuple = (k_str,)
        if not isinstance(key_tuple, tuple):
            key_tuple = (key_tuple,)
        model._probs[key_tuple] = v
    return model


def _rebuild_linear(model_dict, all_records, stats, indeg, hop_distances, cfg):
    """Reconstruct a ``LinearScorerModel`` from its serialised dict.

    The ``_url_fvecs`` lookup table is rebuilt from *all_records* (feature
    vectors must be recomputed since they are not saved by the trainer).

    Parameters
    ----------
    model_dict    : dict loaded from ``model_linear_scorer.json``
    all_records   : list of record dicts
    stats         : dataset statistics dict
    indeg         : in-degree map
    hop_distances : hop-distance map
    cfg           : feature config dict

    Returns
    -------
    LinearScorerModel with weights loaded and ``_url_fvecs`` populated
    """
    model = LinearScorerModel(
        learning_rate=model_dict.get("learning_rate", 0.01),
        epochs=model_dict.get("epochs", 50),
    )
    model.weights = model_dict.get("weights")
    # Rebuild the feature vector lookup so predict() works.
    model._url_fvecs = {}
    for rec in all_records:
        fv = extract_record_fvec(rec, stats, indeg, hop_distances, cfg)
        model._url_fvecs[rec["url"]] = fv
    return model


def _quick_retrain_knn_ngram(
    all_records, stats, indeg, hop_distances, cfg, context_size, seed=42
):
    """Generate a small set of traversal samples and train fresh KNN / NGram models.

    Used when the saved JSON for those models is summary-only (the trainer
    does not persist the full ``_store`` for KNN or the full ``_probs`` for
    NGram because of file-size concerns).

    Parameters
    ----------
    all_records   : list of record dicts
    stats         : dataset statistics dict
    indeg         : in-degree map
    hop_distances : hop-distance map
    cfg           : feature config dict
    context_size  : int  context window size
    seed          : int  master random seed

    Returns
    -------
    (knn_model, ngram_model) – freshly trained instances
    """

    _quick_args = types.SimpleNamespace(
        strategies=sorted(ALL_STRATEGIES),
        num_runs_per_strategy=3,
        min_steps=5,
        max_steps=0,
        context_size=context_size,
        prediction_horizon=1,
        train_test_split=1.0,
        seed=seed,
        verbose=0,
    )

    samples, _ = generate_samples(
        all_records,
        _quick_args,
        stats,
        indeg,
        hop_distances,
        verbose=0,
    )

    knn = KNNFeatureModel(k=5)
    knn.fit(samples, stats, indeg, hop_distances, cfg)

    ngram = NGramURLModel(n=2)
    ngram.fit(samples)

    return knn, ngram


def load_models(model_dir, all_records, stats, indeg, hop_distances, cfg,
                context_size=3, verbose=0):
    """Load all available trained models from *model_dir*.

    For Markov and LinearScorer, the full model is reconstructed from the
    saved JSON.  For KNN and NGram (summary-only JSON), lightweight models
    are re-trained on the fly from a quick traversal sample set.

    Parameters
    ----------
    model_dir     : str or Path  directory containing model JSON files
    all_records   : list of record dicts
    stats         : dataset statistics dict
    indeg         : in-degree map
    hop_distances : hop-distance map
    cfg           : feature config dict
    context_size  : int  context window size (used for quick re-training)
    verbose       : int  verbosity level

    Returns
    -------
    dict  ``{model_name: model_instance}``
    """
    model_dir = pathlib.Path(model_dir)
    models = {}

    # Markov
    markov_path = model_dir / "model_markov.json"
    if markov_path.exists():
        with open(markov_path, encoding="utf-8") as fh:
            d = json.load(fh)
        models["markov"] = _rebuild_markov(d)
        if verbose >= 1:
            print(f"  Loaded markov model from {markov_path}")
    else:
        if verbose >= 1:
            print(f"  [skip] {markov_path} not found")

    # Linear scorer
    linear_path = model_dir / "model_linear_scorer.json"
    if linear_path.exists():
        with open(linear_path, encoding="utf-8") as fh:
            d = json.load(fh)
        models["linear_scorer"] = _rebuild_linear(
            d, all_records, stats, indeg, hop_distances, cfg
        )
        if verbose >= 1:
            print(f"  Loaded linear_scorer model from {linear_path}")
    else:
        if verbose >= 1:
            print(f"  [skip] {linear_path} not found")

    # KNN / NGram – always (re-)train on the fly because the saved JSON is
    # summary-only.  Check whether the files exist at least so we can emit
    # a helpful message if neither saved file nor on-the-fly training is
    # possible.
    need_quick = True
    knn_path = model_dir / "model_knn_feature.json"
    ngram_path = model_dir / "model_ngram_url.json"

    if not knn_path.exists() and not ngram_path.exists() and not all_records:
        need_quick = False
        if verbose >= 1:
            print("  [skip] KNN / NGram model files missing and no records for re-train")

    if need_quick and all_records:
        if verbose >= 1:
            print("  Re-training KNN and NGram models on-the-fly …")
        knn, ngram = _quick_retrain_knn_ngram(
            all_records, stats, indeg, hop_distances, cfg, context_size
        )
        models["knn_feature"] = knn
        models["ngram_url"] = ngram

    # Build ensemble from whatever sub-models are available
    sub_names = [n for n in ["markov", "knn_feature", "ngram_url", "linear_scorer"]
                 if n in models]
    if len(sub_names) >= 2:
        sub = {n: models[n] for n in sub_names}
        models["ensemble"] = EnsembleModel(sub)
        if verbose >= 1:
            print(f"  Ensemble built from: {', '.join(sub_names)}")

    return models


# ---------------------------------------------------------------------------
# Viral/Trending detection helpers
# ---------------------------------------------------------------------------

def _make_fake_context(url, url_to_record, all_records, context_size, rng):
    """Build a fake context window ending at *url*.

    Samples ``context_size - 1`` random predecessor records plus *url* itself.

    Parameters
    ----------
    url          : str  the target URL to place at the end of the context
    url_to_record : dict  ``{url: record_dict}``
    all_records  : list of all record dicts
    context_size : int
    rng          : random.Random

    Returns
    -------
    list of record dicts  (length == context_size)
    """
    target_rec = url_to_record.get(url)
    if target_rec is None:
        return []
    if context_size <= 1:
        return [target_rec]
    predecessors = [r for r in all_records if r["url"] != url]
    if not predecessors:
        return [target_rec] * context_size
    sampled = rng.choices(predecessors, k=context_size - 1)
    return sampled + [target_rec]


def compute_viral_scores(
    urls_to_classify,
    all_records,
    url_to_record,
    models,
    stats,
    indeg,
    hop_distances,
    cfg,
    context_size=3,
    num_contexts=5,
    top_k=10,
    seed=42,
):
    """Measure how often each URL in *urls_to_classify* appears as a top-K
    next-URL prediction across multiple models and diverse context windows.

    A URL earns a **viral hit** each time it appears in a model's top-K
    predictions for a given context window.  The final viral score is the
    fraction of (model × context) combinations that returned the URL in
    their top-K list.

    Parameters
    ----------
    urls_to_classify : list of str  URLs being analysed
    all_records      : list of all record dicts
    url_to_record    : dict ``{url: record_dict}``
    models           : dict ``{name: model_instance}``
    stats            : dataset statistics dict
    indeg            : in-degree map
    hop_distances    : hop-distance map
    cfg              : feature config dict
    context_size     : int  context window size per prediction
    num_contexts     : int  number of diverse context windows per URL
    top_k            : int  how many predictions to check per model
    seed             : int  master random seed

    Returns
    -------
    dict  ``{url: viral_score_0_to_1}``
    """
    all_urls = [r["url"] for r in all_records]
    rng = random.Random(seed)
    viral_scores = {}

    base_models = {
        n: m for n, m in models.items()
        if n in {"markov", "knn_feature", "ngram_url", "linear_scorer"}
    }
    if not base_models:
        return {u: 0.0 for u in urls_to_classify}

    total_combos = len(base_models) * num_contexts

    for target_url in urls_to_classify:
        hit_count = 0
        # Build several diverse context windows
        contexts = [
            _make_fake_context(target_url, url_to_record, all_records, context_size, rng)
            for _ in range(num_contexts)
        ]
        for ctx in contexts:
            if not ctx:
                continue
            for model_name, model in base_models.items():
                try:
                    if model_name == "knn_feature":
                        ranked = model.predict(
                            ctx, all_urls,
                            stats=stats, indeg=indeg,
                            hop_distances=hop_distances, cfg=cfg,
                            top_k=top_k,
                        )
                    else:
                        ranked = model.predict(ctx, all_urls, top_k=top_k)
                except Exception:
                    continue
                predicted = {u for u, _ in ranked}
                if target_url in predicted:
                    hit_count += 1

        viral_scores[target_url] = hit_count / max(total_combos, 1)

    return viral_scores


# ---------------------------------------------------------------------------
# Per-URL next-URL predictions
# ---------------------------------------------------------------------------

def predict_next_urls(
    url,
    url_to_record,
    all_records,
    models,
    stats,
    indeg,
    hop_distances,
    cfg,
    context_size=3,
    top_k=5,
    seed=42,
):
    """Predict top next URLs for a given *url* using the ensemble (or best
    available model), building a synthetic context window.

    Parameters
    ----------
    url           : str
    url_to_record : dict ``{url: record_dict}``
    all_records   : list of all record dicts
    models        : dict ``{name: model_instance}``
    stats, indeg, hop_distances, cfg : forwarded to models
    context_size  : int
    top_k         : int  how many next URLs to return
    seed          : int  random seed for context generation

    Returns
    -------
    list of (url, score) tuples
    """
    rng = random.Random(seed)
    ctx = _make_fake_context(url, url_to_record, all_records, context_size, rng)
    if not ctx:
        return []

    all_urls = [r["url"] for r in all_records]

    # Prefer ensemble, then linear, then markov, then ngram, then knn
    for preferred in ["ensemble", "linear_scorer", "markov", "ngram_url", "knn_feature"]:
        model = models.get(preferred)
        if model is None:
            continue
        try:
            if preferred == "ensemble":
                ranked = model.predict(
                    ctx, all_urls,
                    top_k=top_k,
                    stats=stats, indeg=indeg,
                    hop_distances=hop_distances, cfg=cfg,
                )
            elif preferred == "knn_feature":
                ranked = model.predict(
                    ctx, all_urls,
                    stats=stats, indeg=indeg,
                    hop_distances=hop_distances, cfg=cfg,
                    top_k=top_k,
                )
            else:
                ranked = model.predict(ctx, all_urls, top_k=top_k)
            if ranked:
                return ranked
        except Exception:
            continue

    return []


# ---------------------------------------------------------------------------
# Quantum-outlier scores
# ---------------------------------------------------------------------------

def compute_quantum_outlier_scores(records):
    """For each record, compute the average cosine similarity of its angle
    vector against all other records' angle vectors.

    Low average similarity ⇒ Quantum Outlier.

    Parameters
    ----------
    records : list of record dicts

    Returns
    -------
    dict  ``{url: avg_cosine_similarity}``
    """
    n = len(records)
    if n == 0:
        return {}
    if n == 1:
        return {records[0]["url"]: 1.0}

    scores = {}
    for i, rec in enumerate(records):
        a = rec.get("angles", [0.0, 0.0, 0.0, 0.0])
        sim_sum = 0.0
        for j, other in enumerate(records):
            if i == j:
                continue
            b = other.get("angles", [0.0, 0.0, 0.0, 0.0])
            sim_sum += cosine_similarity(a, b)
        scores[rec["url"]] = sim_sum / (n - 1)

    return scores


# ---------------------------------------------------------------------------
# Archetype confidence scoring
# ---------------------------------------------------------------------------

def _sigmoid_score(value, threshold, sharpness=5.0):
    """Map a raw value to a [0,1] confidence score centred on *threshold*.

    Uses a logistic function so that values near the threshold get a
    score near 0.5, and values well above/below get scores near 1.0/0.0.

    Parameters
    ----------
    value     : float  the raw feature value
    threshold : float  the decision boundary
    sharpness : float  controls the steepness of the sigmoid (higher = steeper)

    Returns
    -------
    float in [0, 1]
    """
    if threshold == 0.0:
        return 1.0 if value > 0 else 0.5
    normalised = (value - threshold) / (abs(threshold) + _EPSILON)
    return 1.0 / (1.0 + math.exp(-sharpness * normalised))


def _inv_sigmoid_score(value, threshold, sharpness=5.0):
    """Confidence that *value* is **below** *threshold*."""
    return 1.0 - _sigmoid_score(value, threshold, sharpness)


def classify_url(
    url,
    url_to_record,
    stats,
    indeg,
    hop_distances,
    thresholds,
    viral_scores,
    quantum_scores,
    models,
    all_records,
    cfg,
    top_k=5,
    context_size=3,
    seed=42,
):
    """Compute a full characteristic profile for a single URL.

    Parameters
    ----------
    url           : str
    url_to_record : dict ``{url: record_dict}``
    stats         : dataset statistics dict
    indeg         : in-degree map
    hop_distances : hop-distance map
    thresholds    : dict from ``compute_thresholds()``
    viral_scores  : dict ``{url: float}`` from ``compute_viral_scores()``
    quantum_scores: dict ``{url: float}`` from ``compute_quantum_outlier_scores()``
    models        : dict ``{name: model_instance}``
    all_records   : list of all record dicts
    cfg           : feature config dict
    top_k         : int  number of next-URL predictions
    context_size  : int
    seed          : int

    Returns
    -------
    dict with keys:
        url, found, archetypes, confidences, features, angles, feature_range,
        next_urls, importance_score
    """
    rec = url_to_record.get(url)
    if rec is None:
        return {
            "url": url,
            "found": False,
            "archetypes": [],
            "confidences": {n: 0.0 for n in ARCHETYPE_NAMES},
            "features": {},
            "angles": [],
            "feature_range": 0.0,
            "next_urls": [],
            "importance_score": 0.0,
        }

    f = rec["features"]
    num_links = f[IDX_NUM_LINKS]
    text_length = f[IDX_TEXT_LENGTH]
    num_headers = f[IDX_NUM_HEADERS]
    num_images = f[IDX_NUM_IMAGES]
    angles = rec.get("angles", [0.0, 0.0, 0.0, 0.0])
    feat_range = rec.get("feature_max", 0) - rec.get("feature_min", 0)
    this_indeg = indeg.get(url, 0)
    this_hop = hop_distances.get(url, 0)
    gateway_ratio = _safe_div(num_links, text_length)

    t = thresholds

    # ---- 1. Hub Page ----
    hub_links_conf = _sigmoid_score(num_links, t["p75_links"])
    hub_indeg_conf = _sigmoid_score(this_indeg, t["p75_indeg"])
    hub_conf = (hub_links_conf + hub_indeg_conf) / 2.0

    # ---- 2. Authority Page ----
    # High in-degree, moderate/low outgoing links
    auth_indeg_conf = _sigmoid_score(this_indeg, t["p75_indeg"])
    auth_links_conf = _inv_sigmoid_score(num_links, t["p75_links"])
    auth_conf = (auth_indeg_conf + auth_links_conf) / 2.0

    # ---- 3. Content-Rich Page ----
    content_text_conf = _sigmoid_score(text_length, t["p75_text"])
    content_hdrs_conf = _sigmoid_score(num_headers, t["p50_headers"])
    content_conf = (content_text_conf + content_hdrs_conf) / 2.0

    # ---- 4. Visual Page ----
    visual_conf = _sigmoid_score(num_images, t["p75_images"])

    # ---- 5. Minimal/Leaf Page ----
    minimal_links_conf = _inv_sigmoid_score(num_links, t["p25_links"])
    minimal_text_conf = _inv_sigmoid_score(text_length, t["p25_text"])
    minimal_conf = (minimal_links_conf + minimal_text_conf) / 2.0

    # ---- 6. High-Complexity Page ----
    complex_conf = _sigmoid_score(feat_range, t["p75_ranges"])

    # ---- 7. Viral/Trending ----
    viral_raw = viral_scores.get(url, 0.0)
    viral_conf = float(viral_raw)  # already in [0,1]

    # ---- 8. Quantum-Outlier ----
    # Low average similarity ⇒ high outlier confidence; threshold = p25 of
    # avg similarities (lower quartile of similarity = most outlying)
    avg_sim = quantum_scores.get(url, 1.0)
    all_sims = list(quantum_scores.values())
    p25_sim = _percentile(all_sims, 25) if all_sims else 0.0
    quantum_conf = _inv_sigmoid_score(avg_sim, p25_sim, sharpness=5.0)

    # ---- 9. Gateway Page ----
    gateway_conf = _sigmoid_score(gateway_ratio, t["p75_gateway"])

    # ---- 10. Deep Page ----
    deep_conf = _sigmoid_score(this_hop, t["p75_hops"])

    confidences = {
        "Hub Page": hub_conf,
        "Authority Page": auth_conf,
        "Content-Rich Page": content_conf,
        "Visual Page": visual_conf,
        "Minimal/Leaf Page": minimal_conf,
        "High-Complexity Page": complex_conf,
        "Viral/Trending": viral_conf,
        "Quantum-Outlier": quantum_conf,
        "Gateway Page": gateway_conf,
        "Deep Page": deep_conf,
    }

    # Threshold for "active" archetype: confidence ≥ 0.5
    THRESHOLD = 0.5
    active_archetypes = [name for name in ARCHETYPE_NAMES
                         if confidences[name] >= THRESHOLD]

    # Composite importance score: weighted average of all confidence scores
    weights = {
        "Hub Page": 1.2,
        "Authority Page": 1.1,
        "Content-Rich Page": 1.0,
        "Visual Page": 0.8,
        "Minimal/Leaf Page": 0.5,
        "High-Complexity Page": 0.9,
        "Viral/Trending": 1.3,
        "Quantum-Outlier": 0.7,
        "Gateway Page": 1.0,
        "Deep Page": 0.6,
    }
    total_weight = sum(weights.values())
    importance = sum(confidences[n] * weights[n] for n in ARCHETYPE_NAMES) / total_weight

    # Next-URL predictions
    next_urls = predict_next_urls(
        url, url_to_record, all_records, models,
        stats, indeg, hop_distances, cfg,
        context_size=context_size, top_k=top_k, seed=seed,
    )

    return {
        "url": url,
        "found": True,
        "archetypes": active_archetypes,
        "confidences": confidences,
        "features": {
            "num_links": num_links,
            "text_length": text_length,
            "num_headers": num_headers,
            "num_images": num_images,
        },
        "angles": angles,
        "feature_range": feat_range,
        "next_urls": next_urls,
        "importance_score": importance,
    }


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def _fmt_check(active):
    return "✓" if active else "✗"


def print_profile(profile, top_k=5):
    """Pretty-print a single URL characteristic profile.

    Parameters
    ----------
    profile : dict  result from ``classify_url()``
    top_k   : int  maximum next-URL predictions to show
    """
    sep = "=" * 64
    thin = "-" * 64
    url = profile["url"]

    print(sep)
    print("  URL CHARACTERISTIC PROFILE")
    print(sep)

    if not profile["found"]:
        print(f"  URL: {url}")
        print(f"  [WARNING] URL not found in dataset – skipping.")
        print(sep)
        return

    print(f"  URL: {url}")
    print(f"  {thin}")
    print("  Archetypes:")
    confs = profile["confidences"]
    for name in ARCHETYPE_NAMES:
        c = confs[name]
        mark = _fmt_check(c >= 0.5)
        print(f"    {mark} {name:<26} (confidence: {c:.2f})")

    print()
    print(f"  Importance Score: {profile['importance_score']:.2f}")
    print()
    print("  Raw Features:")
    f = profile["features"]
    print(
        f"    num_links={f['num_links']}  "
        f"text_length={f['text_length']}  "
        f"num_headers={f['num_headers']}  "
        f"num_images={f['num_images']}"
    )
    ang = profile["angles"]
    ang_str = "[" + ", ".join(f"{a:.2f}" for a in ang) + "]"
    print(f"    angles={ang_str}")
    print(f"    feature_range={profile['feature_range']:.1f}")

    next_urls = profile["next_urls"][:top_k]
    if next_urls:
        print()
        print(f"  Predicted Next URLs (top {len(next_urls)}):")
        for rank, (nurl, score) in enumerate(next_urls, start=1):
            print(f"    {rank}. {nurl:<56} (score: {score:.3f})")
    else:
        print()
        print("  Predicted Next URLs: (no predictions available)")

    print(sep)


def print_summary_table(profiles):
    """Print a summary table of archetype distribution across analysed URLs.

    Parameters
    ----------
    profiles : list of profile dicts from ``classify_url()``
    """
    found = [p for p in profiles if p["found"]]
    n = max(len(found), 1)

    sep = "=" * 64
    print()
    print(sep)
    print("  DATASET CHARACTERISTIC DISTRIBUTION")
    print(sep)
    header = f"  {'Archetype':<26}  {'Count':>6}  {'% of analyzed':>14}"
    print(header)
    print("  " + "─" * 50)
    for name in ARCHETYPE_NAMES:
        count = sum(
            1 for p in found if p["confidences"].get(name, 0.0) >= 0.5
        )
        pct = count / n * 100
        print(f"  {name:<26}  {count:>6}  {pct:>13.1f}%")
    print(sep)


# ---------------------------------------------------------------------------
# CLI argument parsing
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
    """Return the CLI argument parser for the predictor."""
    parser = argparse.ArgumentParser(
        prog="qiskit-navigator2-ai-predictor",
        description=(
            "Classifies URLs from encoded records into semantic archetypes "
            "using pre-trained AI models from qiskit-navigator2-ai-trainer."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "input_json",
        help="Path to encoded JSON from qiskit-website-recursive-encoder2.py",
    )

    # ---- URL selection ----
    ug = parser.add_argument_group("URL selection (choose one)")
    url_group = ug.add_mutually_exclusive_group()
    url_group.add_argument(
        "--urls",
        nargs="+",
        metavar="URL",
        help="Space-separated list of URLs to classify",
    )
    url_group.add_argument(
        "--url-file",
        metavar="FILE",
        help="Text file with one URL per line to classify",
    )
    url_group.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt user for URLs one at a time (enter blank line to finish)",
    )
    url_group.add_argument(
        "--all",
        action="store_true",
        dest="classify_all",
        help="Classify ALL URLs in the dataset",
    )

    # ---- Model / output options ----
    parser.add_argument(
        "--model-dir",
        default="./ai_trainer_output",
        metavar="DIR",
        help="Directory containing saved model JSON files",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        metavar="K",
        help="Number of next-URL predictions to show per input URL",
    )
    parser.add_argument(
        "--output-json",
        metavar="FILE",
        help="Optional path to save full JSON results",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=0,
        choices=[0, 1, 2],
        metavar="LEVEL",
        help="Verbosity level: 0=quiet, 1=summary, 2=detailed",
    )

    # ---- Prediction parameters ----
    parser.add_argument(
        "--context-size",
        type=int,
        default=3,
        metavar="N",
        help="Context window size for model predictions",
    )
    parser.add_argument(
        "--num-viral-contexts",
        type=int,
        default=5,
        metavar="N",
        help="Number of diverse context windows sampled per URL for viral scoring",
    )
    parser.add_argument(
        "--viral-top-k",
        type=int,
        default=10,
        metavar="K",
        help="Top-K predictions per model checked when computing viral scores",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )

    # ---- Feature engineering (mirrors trainer) ----
    fe = parser.add_argument_group("Feature engineering")
    fe.add_argument(
        "--use-graph-features",
        type=_str2bool,
        default=True,
        metavar="BOOL",
        help="Include graph features (in-degree, hop-distance) in feature vectors",
    )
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
        help="Include raw feature values in feature vectors",
    )
    fe.add_argument(
        "--feature-normalization",
        choices=["none", "minmax", "zscore"],
        default="minmax",
        help="Feature normalisation strategy",
    )

    return parser


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    """Parse CLI arguments, run classification, and print/save results."""
    parser = build_argument_parser()
    args = parser.parse_args()

    # ---- Load records ----
    if args.verbose >= 1:
        print(f"Loading records from {args.input_json} …")
    all_records = load_records(args.input_json)
    if args.verbose >= 1:
        print(f"  {len(all_records)} records loaded.")

    # ---- Build graph structures ----
    if args.verbose >= 1:
        print("Building link graph and computing dataset statistics …")
    adj, indeg = build_link_graph(all_records)
    hop_distances = compute_hop_distances(all_records, adj)
    stats = compute_dataset_stats(all_records)

    if args.verbose >= 2:
        print(
            f"  Link graph: {len(adj)} nodes, "
            f"indeg range [{min(indeg.values(), default=0)}, "
            f"{max(indeg.values(), default=0)}]"
        )

    # ---- Feature config ----
    cfg = {
        "use_angles": args.use_angles,
        "use_raw_features": args.use_raw_features,
        "use_graph_features": args.use_graph_features,
        "feature_normalization": args.feature_normalization,
    }

    # ---- Load models ----
    if args.verbose >= 1:
        print(f"Loading models from {args.model_dir} …")
    models = load_models(
        args.model_dir,
        all_records,
        stats,
        indeg,
        hop_distances,
        cfg,
        context_size=args.context_size,
        verbose=args.verbose,
    )
    if args.verbose >= 1:
        print(f"  Available models: {', '.join(models) or 'none'}")
    if not models:
        print(
            "Warning: No models loaded.  Next-URL predictions will be empty.  "
            "Run qiskit-navigator2-ai-trainer.py first to generate model files.",
            file=sys.stderr,
        )

    # ---- Build URL→record lookup ----
    url_to_record = {r["url"]: r for r in all_records}
    all_dataset_urls = [r["url"] for r in all_records]

    # ---- Collect URLs to classify ----
    if args.classify_all:
        target_urls = list(all_dataset_urls)
    elif args.urls:
        target_urls = list(args.urls)
    elif args.url_file:
        url_file_path = pathlib.Path(args.url_file)
        if not url_file_path.exists():
            sys.exit(f"Error: URL file not found: {args.url_file}")
        with open(url_file_path, encoding="utf-8") as fh:
            target_urls = [line.strip() for line in fh if line.strip()]
        if args.verbose >= 1:
            print(f"  Read {len(target_urls)} URLs from {args.url_file}")
    elif args.interactive:
        target_urls = []
        print("Interactive mode – enter one URL per line (blank line to finish):")
        while True:
            try:
                line = input("  URL> ").strip()
            except EOFError:
                break
            if not line:
                break
            target_urls.append(line)
    else:
        parser.print_help()
        sys.exit(
            "\nError: Specify one of --urls, --url-file, --interactive, or --all."
        )

    if not target_urls:
        sys.exit("Error: No URLs to classify.")

    # Warn about unknown URLs
    unknown = [u for u in target_urls if u not in url_to_record]
    known = [u for u in target_urls if u in url_to_record]
    if unknown:
        for u in unknown:
            print(
                f"Warning: URL not found in dataset, will be skipped: {u}",
                file=sys.stderr,
            )
    if not known and not args.classify_all:
        # Show warning profiles anyway so the user sees formatted output
        pass

    # ---- Pre-compute global scores ----
    if args.verbose >= 1:
        print("Computing quantum-outlier scores …")
    quantum_scores = compute_quantum_outlier_scores(all_records)

    # Compute viral scores only for target URLs (performance optimisation)
    urls_for_viral = target_urls if not args.classify_all else all_dataset_urls
    if args.verbose >= 1:
        print(
            f"Computing viral/trending scores for {len(urls_for_viral)} URLs …"
            " (this may take a moment)"
        )
    viral_scores = compute_viral_scores(
        urls_for_viral,
        all_records,
        url_to_record,
        models,
        stats,
        indeg,
        hop_distances,
        cfg,
        context_size=args.context_size,
        num_contexts=args.num_viral_contexts,
        top_k=args.viral_top_k,
        seed=args.seed,
    )

    thresholds = compute_thresholds(all_records, stats, indeg, hop_distances)

    # ---- Classify each URL ----
    if args.verbose >= 1:
        print(f"\nClassifying {len(target_urls)} URL(s) …\n")

    profiles = []
    for url in target_urls:
        profile = classify_url(
            url,
            url_to_record,
            stats,
            indeg,
            hop_distances,
            thresholds,
            viral_scores,
            quantum_scores,
            models,
            all_records,
            cfg,
            top_k=args.top_k,
            context_size=args.context_size,
            seed=args.seed,
        )
        profiles.append(profile)
        print_profile(profile, top_k=args.top_k)

    # ---- Summary table ----
    print_summary_table(profiles)

    # ---- Optional JSON export ----
    if args.output_json:
        out_path = pathlib.Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        serialisable = []
        for p in profiles:
            entry = dict(p)
            # Convert next_urls list of tuples to list of dicts for JSON
            entry["next_urls"] = [
                {"url": u, "score": s} for u, s in p.get("next_urls", [])
            ]
            serialisable.append(entry)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(serialisable, fh, indent=2, ensure_ascii=False)
        print(f"\n  Results saved → {out_path}")


if __name__ == "__main__":
    main()
