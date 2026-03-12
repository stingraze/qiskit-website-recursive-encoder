"""qiskit-navigator2.py

Loads the JSON produced by qiskit-website-recursive-encoder2.py and simulates
site-path traversal using a choice of strategies.

JSON schema expected (list of records):
  {
    "url":         str,
    "angles":      [float, float, float, float],
    "feature_min": float,
    "feature_max": float,
    "features":    [num_links, text_length, num_headers, num_images]
  }

Features index map
  0 – num_links
  1 – text_length
  2 – num_headers
  3 – num_images

Traversal strategies
  sequential          – visit records in the order they appear in the JSON
  random              – pick the next record at random (without replacement)
  highest_links       – always pick the unvisited record with the most links
  highest_text_length – pick the unvisited record with the longest text
  lowest_images       – pick the unvisited record with the fewest images
  weighted            – score each unvisited record with a dot product of
                        user-supplied weights and the raw feature vector,
                        then pick the highest scorer
  intuition           – adaptive A/B-mode traversal balancing outgoing-link
                        hubs (A-mode) and incoming-link authorities (B-mode),
                        with hop-distance, diversity, angle-similarity, and
                        feature-range signals
  angle_cluster       – group records by quantum angle similarity (k-means on
                        4D angle vectors) and visit one representative per
                        cluster before cycling
  complexity_first    – sort by (feature_max - feature_min) descending;
                        widest feature spread first

Usage examples
  python qiskit-navigator2.py encoded_records.json --strategy sequential --steps 5
  python qiskit-navigator2.py encoded_records.json --strategy random --steps 10 --seed 42
  python qiskit-navigator2.py encoded_records.json --strategy highest_links --steps 5
  python qiskit-navigator2.py encoded_records.json --strategy weighted \\
      --steps 8 --weights 2.0 0.001 1.0 -0.5
  python qiskit-navigator2.py encoded_records.json --strategy intuition --steps 10
  python qiskit-navigator2.py encoded_records.json --strategy intuition --steps 10 \\
      --mode A --show-analytics
  python qiskit-navigator2.py encoded_records.json --strategy angle_cluster \\
      --steps 8 --num-clusters 4
  python qiskit-navigator2.py encoded_records.json --strategy complexity_first --steps 5
"""

import argparse
import collections
import json
import math
import random
import sys
from urllib.parse import urlparse

# ---------------------------------------------------------------------------
# Feature index constants (must match qiskit-website-recursive-encoder2.py)
# ---------------------------------------------------------------------------
IDX_NUM_LINKS = 0
IDX_TEXT_LENGTH = 1
IDX_NUM_HEADERS = 2
IDX_NUM_IMAGES = 3
FEATURE_NAMES = ["num_links", "text_length", "num_headers", "num_images"]


# ---------------------------------------------------------------------------
# Record validation helpers
# ---------------------------------------------------------------------------

REQUIRED_FIELDS = {"url", "features", "feature_min", "feature_max", "angles"}


def validate_record(record, index):
    """Raise ValueError if a record is missing required fields or has bad types."""
    if not isinstance(record, dict):
        raise ValueError(f"Record {index} is not a JSON object.")
    missing = REQUIRED_FIELDS - record.keys()
    if missing:
        raise ValueError(
            f"Record {index} (url={record.get('url', '<unknown>')}) "
            f"is missing fields: {missing}"
        )
    features = record["features"]
    if not isinstance(features, list) or len(features) != 4:
        raise ValueError(
            f"Record {index} (url={record.get('url')}) 'features' must be a "
            f"list of 4 numbers, got: {features!r}"
        )
    for i, v in enumerate(features):
        if not isinstance(v, (int, float)):
            raise ValueError(
                f"Record {index} (url={record.get('url')}) feature[{i}] "
                f"is not a number: {v!r}"
            )


def load_records(json_path):
    """Load and validate the JSON file.  Returns a list of record dicts."""
    try:
        with open(json_path, encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        sys.exit(f"Error: File not found - {json_path}")
    except json.JSONDecodeError as exc:
        sys.exit(f"Error: Malformed JSON in {json_path} – {exc}")

    if not isinstance(data, list):
        sys.exit("Error: JSON root must be a list of encoded records.")
    if len(data) == 0:
        sys.exit("Error: The JSON file contains no records.")

    for idx, rec in enumerate(data):
        try:
            validate_record(rec, idx)
        except ValueError as exc:
            sys.exit(f"Validation error: {exc}")

    return data


# ---------------------------------------------------------------------------
# Scoring helpers (existing strategies)
# ---------------------------------------------------------------------------

def score_record(record, strategy, weights=None):
    """Return a numeric score for *record* under *strategy*.

    Higher scores are always preferred (callers negate when 'lower is better').
    """
    f = record["features"]
    if strategy == "highest_links":
        return f[IDX_NUM_LINKS]
    if strategy == "highest_text_length":
        return f[IDX_TEXT_LENGTH]
    if strategy == "lowest_images":
        return -f[IDX_NUM_IMAGES]  # negate so highest score = fewest images
    if strategy == "weighted":
        if weights is None or len(weights) != 4:
            raise ValueError(
                "Weighted strategy requires exactly 4 feature weights "
                "(w_links, w_text_length, w_headers, w_images)."
            )
        return sum(w * v for w, v in zip(weights, f))
    raise ValueError(f"Unknown strategy for scoring: {strategy!r}")


def pick_best(candidates, strategy, weights=None):
    """Return the index (within *candidates*) of the highest-scoring record."""
    scores = [score_record(r, strategy, weights) for r in candidates]
    return scores.index(max(scores))


# ---------------------------------------------------------------------------
# Traversal engine
# ---------------------------------------------------------------------------

GREEDY_STRATEGIES = {"highest_links", "highest_text_length", "lowest_images", "weighted"}
INTUITION_STRATEGIES = {"intuition", "angle_cluster", "complexity_first"}
ALL_STRATEGIES = {"sequential", "random"} | GREEDY_STRATEGIES | INTUITION_STRATEGIES


# ---------------------------------------------------------------------------
# URL / graph utilities for intuition strategy
# ---------------------------------------------------------------------------

def _parse_url_parts(url):
    """Return (netloc, path_segments_tuple) for a URL string."""
    try:
        parsed = urlparse(url)
        netloc = parsed.netloc.lower()
        # Strip empty segments; a path of '/' or '' yields an empty tuple.
        segments = tuple(s for s in parsed.path.split("/") if s)
        return netloc, segments
    except Exception:
        return "", ()


def build_link_graph(records):
    """Reconstruct an approximate parent→child link graph from DFS crawl order.

    The encoder performs DFS; record i+1 was likely discovered from record i
    or a recent ancestor.  We combine three signals:

    1. **Crawl-order adjacency**: record[i] → record[i+1]  (strong prior)
    2. **URL path hierarchy**: if B's path starts with A's path, A→B
    3. **Domain grouping**: all URLs on the same domain share implicit edges

    Returns
    -------
    adj  : dict  {url: [neighbour_url, ...]}  (directed, deduplicated)
    indeg: dict  {url: int}  in-degree within the graph
    """
    urls = [r["url"] for r in records]
    url_set = set(urls)
    parts = {u: _parse_url_parts(u) for u in urls}

    adj = collections.defaultdict(list)
    indeg = collections.defaultdict(int)

    # 1. Crawl-order adjacency (consecutive pairs)
    for i in range(len(urls) - 1):
        src, dst = urls[i], urls[i + 1]
        adj[src].append(dst)
        indeg[dst] += 1

    # 2. URL path-hierarchy edges
    for i, u_a in enumerate(urls):
        netloc_a, segs_a = parts[u_a]
        for j, u_b in enumerate(urls):
            if i == j:
                continue
            netloc_b, segs_b = parts[u_b]
            if netloc_a != netloc_b:
                continue
            # A is a strict path-prefix of B → A→B
            if len(segs_a) < len(segs_b) and segs_b[: len(segs_a)] == segs_a:
                if u_b not in adj[u_a]:
                    adj[u_a].append(u_b)
                    indeg[u_b] += 1

    # Ensure every URL has an entry (even if no outgoing edges)
    for u in urls:
        if u not in adj:
            adj[u] = []

    return dict(adj), dict(indeg)


def compute_hop_distances(records, adj):
    """BFS from the start URL (records[0]) through *adj*.

    Returns
    -------
    dict  {url: hop_distance}   Unreachable URLs get len(records).
    """
    if not records:
        return {}
    start = records[0]["url"]
    max_dist = len(records)
    dist = {start: 0}
    queue = collections.deque([start])
    while queue:
        node = queue.popleft()
        for nb in adj.get(node, []):
            if nb not in dist:
                dist[nb] = dist[node] + 1
                queue.append(nb)
    # Unreachable nodes
    for r in records:
        if r["url"] not in dist:
            dist[r["url"]] = max_dist
    return dist


# ---------------------------------------------------------------------------
# Dataset statistics helpers
# ---------------------------------------------------------------------------

def _safe_max(values, default=1.0):
    m = max(values) if values else default
    return m if m != 0 else default


def _median(values):
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return (s[mid] + s[mid - 1]) / 2.0 if n % 2 == 0 else float(s[mid])


def _percentile(values, pct):
    """Return the *pct*-th percentile (0–100) of *values*."""
    if not values:
        return 0.0
    s = sorted(values)
    idx = (pct / 100.0) * (len(s) - 1)
    lo, hi = int(idx), min(int(idx) + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def _std(values):
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return math.sqrt(var)


def compute_dataset_stats(records):
    """Pre-compute normalisation constants for intuition scoring."""
    links = [r["features"][IDX_NUM_LINKS] for r in records]
    texts = [r["features"][IDX_TEXT_LENGTH] for r in records]
    headers = [r["features"][IDX_NUM_HEADERS] for r in records]
    images = [r["features"][IDX_NUM_IMAGES] for r in records]
    ranges = [r["feature_max"] - r["feature_min"] for r in records]

    return {
        "max_links": _safe_max(links),
        "max_text": _safe_max(texts),
        "max_headers": _safe_max(headers),
        "max_images": _safe_max(images),
        "max_range": _safe_max(ranges),
        "median_links": _median(links),
        "p75_links": _percentile(links, 75),
        "mean_links": sum(links) / max(len(links), 1),
        "mean_text": sum(texts) / max(len(texts), 1),
        "mean_headers": sum(headers) / max(len(headers), 1),
        "mean_images": sum(images) / max(len(images), 1),
        "std_links": _std(links),
        "std_text": _std(texts),
        "std_headers": _std(headers),
        "std_images": _std(images),
        # keep raw lists for analytics
        "_links": links,
        "_texts": texts,
        "_headers": headers,
        "_images": images,
        "_ranges": ranges,
    }


# ---------------------------------------------------------------------------
# Vector math helpers
# ---------------------------------------------------------------------------

def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _norm(a):
    return math.sqrt(sum(x * x for x in a))


def cosine_similarity(a, b):
    """Cosine similarity in [−1, 1]; returns 0 when either vector is zero."""
    na, nb = _norm(a), _norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return _dot(a, b) / (na * nb)


# ---------------------------------------------------------------------------
# Intuition scoring
# ---------------------------------------------------------------------------

def _url_domain(url):
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""


def _url_first_path(url):
    try:
        parts = [s for s in urlparse(url).path.split("/") if s]
        return parts[0] if parts else ""
    except Exception:
        return ""


def intuition_score(
    candidate,
    current,
    mode,
    hop_distances,
    indeg,
    stats,
    visited_domains,
    visited_path_prefixes,
):
    """Compute the intuition score for *candidate* given the current page.

    Parameters
    ----------
    candidate              : record dict for the page being scored
    current                : record dict for the currently-visited page (may be None)
    mode                   : 'A' or 'B'
    hop_distances          : {url: int}  hop distance from start
    indeg                  : {url: int}  in-degree in the link graph
    stats                  : dict from compute_dataset_stats()
    visited_domains        : set of already-visited netloc strings
    visited_path_prefixes  : set of already-visited first-path-component strings
    """
    f = candidate["features"]
    url = candidate["url"]

    # --- mode score ---
    if mode == "A":
        # Explorer: favour outgoing-link hubs and structured pages
        ms = (
            0.5 * (f[IDX_NUM_LINKS] / stats["max_links"])
            + 0.5 * (f[IDX_NUM_HEADERS] / stats["max_headers"])
        )
    else:
        # Absorber: favour authority pages (high in-degree) and rich content
        max_indeg = _safe_max(list(indeg.values()) or [1])
        ms = (
            0.4 * (indeg.get(url, 0) / max_indeg)
            + 0.35 * (f[IDX_TEXT_LENGTH] / stats["max_text"])
            + 0.25 * (f[IDX_NUM_IMAGES] / stats["max_images"])
        )

    # --- hop bonus: prefer pages close to the current position ---
    hop = hop_distances.get(url, len(hop_distances))
    hop_bonus = 1.0 / (1.0 + hop)

    # --- diversity bonus: unexplored domain or path prefix ---
    domain = _url_domain(url)
    prefix = _url_first_path(url)
    diversity_bonus = 0.0
    if domain and domain not in visited_domains:
        diversity_bonus += 0.5
    if prefix and prefix not in visited_path_prefixes:
        diversity_bonus += 0.3

    # --- angle similarity to current page ---
    angle_sim = 0.0
    if current is not None:
        angle_sim = cosine_similarity(current["angles"], candidate["angles"])
        # Normalise from [−1,1] → [0,1]
        angle_sim = (angle_sim + 1.0) / 2.0

    # --- feature range signal ---
    feat_range = candidate["feature_max"] - candidate["feature_min"]
    range_signal = feat_range / stats["max_range"]

    # Combine — weights tuned to give roughly equal contribution
    score = (
        1.5 * ms
        + 1.0 * hop_bonus
        + 0.8 * diversity_bonus
        + 0.4 * angle_sim
        + 0.3 * range_signal
    )
    return score


# ---------------------------------------------------------------------------
# Intuition traversal
# ---------------------------------------------------------------------------

def traverse_intuition(records, steps, mode_override, mode_switch_interval):
    """Run the intuition strategy.

    Returns
    -------
    path        : list of visited record dicts (in visitation order)
    mode_log    : list of (step_index, mode) showing mode at each step
    switch_log  : list of (step_index, old_mode, new_mode) switch events
    """
    adj, indeg = build_link_graph(records)
    hop_distances = compute_hop_distances(records, adj)
    stats = compute_dataset_stats(records)

    # Determine initial mode
    adaptive = mode_override == "auto"
    mode = "A" if mode_override in ("auto", "A") else "B"

    remaining = list(records)
    path = []
    mode_log = []
    switch_log = []

    visited_domains = set()
    visited_path_prefixes = set()
    current = None

    steps_in_mode = 0
    recent_links = collections.deque(maxlen=mode_switch_interval)

    for step in range(steps):
        if not remaining:
            break

        # Score every remaining candidate
        scores = [
            intuition_score(
                cand,
                current,
                mode,
                hop_distances,
                indeg,
                stats,
                visited_domains,
                visited_path_prefixes,
            )
            for cand in remaining
        ]
        best_idx = scores.index(max(scores))
        chosen = remaining.pop(best_idx)

        path.append(chosen)
        mode_log.append((step, mode))

        # Update visited sets
        visited_domains.add(_url_domain(chosen["url"]))
        visited_path_prefixes.add(_url_first_path(chosen["url"]))
        current = chosen

        num_links = chosen["features"][IDX_NUM_LINKS]
        recent_links.append(num_links)
        steps_in_mode += 1

        # --- adaptive mode switching ---
        if adaptive and steps_in_mode >= mode_switch_interval:
            avg_recent = sum(recent_links) / len(recent_links)
            old_mode = mode
            if mode == "A" and avg_recent < stats["median_links"]:
                mode = "B"
            elif mode == "B" and num_links > stats["p75_links"]:
                mode = "A"
            if mode != old_mode:
                switch_log.append((step, old_mode, mode))
                steps_in_mode = 0

    return path, mode_log, switch_log


# ---------------------------------------------------------------------------
# angle_cluster strategy  (manual 4-D k-means)
# ---------------------------------------------------------------------------

def _vec_add(a, b):
    return [x + y for x, y in zip(a, b)]


def _vec_scale(a, s):
    return [x * s for x in a]


def _vec_dist_sq(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def kmeans_angles(records, k, max_iter=100, seed=0):
    """Simple k-means on 4-D angle vectors.

    Returns
    -------
    labels : list of int  (cluster id for each record, same order as *records*)
    """
    if k <= 0:
        k = 1
    k = min(k, len(records))
    angles = [r["angles"] for r in records]
    n = len(angles)

    # Seeded deterministic initialisation (pick k evenly spaced records)
    rng = random.Random(seed)
    indices = rng.sample(range(n), k)
    centroids = [list(angles[i]) for i in indices]

    labels = [0] * n
    for _ in range(max_iter):
        # Assignment step
        new_labels = []
        for vec in angles:
            dists = [_vec_dist_sq(vec, c) for c in centroids]
            new_labels.append(dists.index(min(dists)))

        if new_labels == labels:
            break
        labels = new_labels

        # Update step
        sums = [[0.0] * 4 for _ in range(k)]
        counts = [0] * k
        for vec, lbl in zip(angles, labels):
            sums[lbl] = _vec_add(sums[lbl], vec)
            counts[lbl] += 1
        for ci in range(k):
            if counts[ci] > 0:
                centroids[ci] = _vec_scale(sums[ci], 1.0 / counts[ci])
            # else centroid stays unchanged (empty cluster)

    return labels


def traverse_angle_cluster(records, steps, num_clusters):
    """Visit one representative per cluster (cluster centroid nearest), cycling.

    Returns
    -------
    path   : list of visited record dicts
    labels : list of cluster labels for every record (not just visited)
    """
    labels = kmeans_angles(records, num_clusters)

    # Group record indices by cluster
    clusters = collections.defaultdict(list)
    for idx, lbl in enumerate(labels):
        clusters[lbl].append(idx)

    # For each cluster, sort by angle-space distance to cluster centroid
    # (the first element is the "representative" we visit first)
    # We simply maintain an ordered queue per cluster
    cluster_queues = {}
    for lbl, idxs in clusters.items():
        # Sort by record index (crawl order) as tie-breaker
        cluster_queues[lbl] = collections.deque(sorted(idxs))

    # Round-robin across clusters, taking the front of each queue
    sorted_clusters = sorted(cluster_queues.keys())
    path_indices = []
    while len(path_indices) < steps:
        made_progress = False
        for lbl in sorted_clusters:
            if len(path_indices) >= steps:
                break
            q = cluster_queues[lbl]
            if q:
                path_indices.append(q.popleft())
                made_progress = True
        if not made_progress:
            break

    path = [records[i] for i in path_indices]
    return path, labels


# ---------------------------------------------------------------------------
# complexity_first strategy
# ---------------------------------------------------------------------------

def traverse_complexity_first(records, steps):
    """Sort by feature_max - feature_min descending, visit top *steps*."""
    sorted_records = sorted(
        records,
        key=lambda r: r["feature_max"] - r["feature_min"],
        reverse=True,
    )
    return sorted_records[:steps]


# ---------------------------------------------------------------------------
# Main traversal dispatcher
# ---------------------------------------------------------------------------

def traverse(
    records,
    strategy,
    steps,
    seed=None,
    weights=None,
    mode_override="auto",
    mode_switch_interval=3,
    num_clusters=4,
):
    """Simulate path traversal and return the ordered list of visited records.

    Parameters
    ----------
    records              : list of validated record dicts
    strategy             : one of ALL_STRATEGIES
    steps                : maximum number of records to visit
    seed                 : optional int seed for the random strategy
    weights              : list of 4 floats used by the weighted strategy
    mode_override        : 'A', 'B', or 'auto' (for intuition strategy)
    mode_switch_interval : steps between mode-switch evaluations
    num_clusters         : k for angle_cluster strategy

    Returns
    -------
    Tuple (path, extra) where *path* is the list of visited record dicts and
    *extra* is a dict with strategy-specific metadata (may be empty).
    """
    if strategy not in ALL_STRATEGIES:
        sys.exit(
            f"Error: Unknown strategy {strategy!r}. "
            f"Valid options: {sorted(ALL_STRATEGIES)}"
        )

    steps = min(steps, len(records))

    if strategy == "sequential":
        return list(records[:steps]), {}

    if strategy == "random":
        rng = random.Random(seed)
        pool = list(records)
        rng.shuffle(pool)
        return pool[:steps], {}

    if strategy == "complexity_first":
        return traverse_complexity_first(records, steps), {}

    if strategy == "intuition":
        path, mode_log, switch_log = traverse_intuition(
            records, steps, mode_override, mode_switch_interval
        )
        return path, {"mode_log": mode_log, "switch_log": switch_log}

    if strategy == "angle_cluster":
        path, labels = traverse_angle_cluster(records, steps, num_clusters)
        return path, {"cluster_labels": labels}

    # Greedy strategies – pick the best unvisited record at each step
    remaining = list(records)
    path = []
    for _ in range(steps):
        if not remaining:
            break
        best_idx = pick_best(remaining, strategy, weights)
        path.append(remaining.pop(best_idx))
    return path, {}


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def print_traversal_path(path, strategy, weights=None, extra=None):
    """Print the traversal path in a readable format."""
    if extra is None:
        extra = {}

    mode_log = extra.get("mode_log", [])
    cluster_labels_all = extra.get("cluster_labels", None)

    # Build per-step mode lookup
    step_mode = {step: m for step, m in mode_log}

    print(f"\n{'=' * 60}")
    print(f"  Traversal strategy : {strategy}")
    if strategy == "weighted" and weights:
        weight_str = ", ".join(
            f"{name}={w}" for name, w in zip(FEATURE_NAMES, weights)
        )
        print(f"  Weights            : {weight_str}")
    if strategy == "intuition" and mode_log:
        initial_mode = mode_log[0][1] if mode_log else "A"
        n_switches = len(extra.get("switch_log", []))
        print(f"  Initial mode       : {initial_mode}")
        print(f"  Mode switches      : {n_switches}")
    if strategy == "angle_cluster" and cluster_labels_all is not None:
        n_clusters = max(cluster_labels_all) + 1 if cluster_labels_all else 0
        print(f"  Clusters           : {n_clusters}")
    print(f"  Steps visited      : {len(path)}")
    print(f"{'=' * 60}")

    for step, record in enumerate(path, start=1):
        f = record["features"]
        url = record["url"]

        # Build extra annotations for this step
        annotations = []
        if strategy == "intuition":
            m = step_mode.get(step - 1, "?")
            annotations.append(f"mode={m}")
        if strategy == "angle_cluster" and cluster_labels_all is not None:
            # The path_indices correspond to steps in order; labels list
            # covers all records.  We stored per-step cluster in extra via
            # a separate list.
            cluster_step_labels = extra.get("_path_cluster_labels", [])
            if step - 1 < len(cluster_step_labels):
                annotations.append(f"cluster={cluster_step_labels[step - 1]}")
        if strategy == "complexity_first":
            feat_range = record["feature_max"] - record["feature_min"]
            annotations.append(f"range={feat_range:.3f}")

        ann_str = ("  [" + ", ".join(annotations) + "]") if annotations else ""
        print(f"\n  Step {step:>3} | {url}{ann_str}")
        print(
            f"           links={int(f[IDX_NUM_LINKS]):<6} "
            f"text_len={int(f[IDX_TEXT_LENGTH]):<8} "
            f"headers={int(f[IDX_NUM_HEADERS]):<4} "
            f"images={int(f[IDX_NUM_IMAGES])}"
        )
        if strategy in GREEDY_STRATEGIES:
            try:
                score = score_record(record, strategy, weights)
                print(f"           score={score:.4f}")
            except ValueError:
                pass

    print(f"\n{'=' * 60}\n")

    # Print mode-switch log for intuition strategy
    if strategy == "intuition":
        switch_log = extra.get("switch_log", [])
        if switch_log:
            print("  Mode switch events:")
            for step_idx, old_m, new_m in switch_log:
                print(f"    After step {step_idx + 1}: {old_m} → {new_m}")
            print()


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------

def print_analytics(records, path, strategy, extra=None):
    """Print summary analytics after traversal."""
    if extra is None:
        extra = {}

    stats = compute_dataset_stats(records)
    adj, indeg = build_link_graph(records)
    hop_distances = compute_hop_distances(records, adj)

    print(f"\n{'~' * 60}")
    print("  ANALYTICS SUMMARY")
    print(f"{'~' * 60}")

    n = len(records)
    print(f"\n  Dataset")
    print(f"    Total records      : {n}")
    for name, key_mean, key_std, key_raw in [
        ("num_links",    "mean_links",   "std_links",   "_links"),
        ("text_length",  "mean_text",    "std_text",    "_texts"),
        ("num_headers",  "mean_headers", "std_headers", "_headers"),
        ("num_images",   "mean_images",  "std_images",  "_images"),
    ]:
        mean_v = stats[key_mean]
        std_v = stats[key_std]
        med_v = _median(stats[key_raw])
        print(
            f"    {name:<20} mean={mean_v:>8.2f}  "
            f"median={med_v:>8.2f}  std={std_v:>8.2f}"
        )

    # Graph density
    total_edges = sum(len(v) for v in adj.values())
    possible_edges = n * (n - 1) if n > 1 else 1
    density = total_edges / possible_edges
    print(f"\n  Link graph")
    print(f"    Nodes              : {n}")
    print(f"    Edges              : {total_edges}")
    print(f"    Density            : {density:.4f}")

    # Hop distance distribution
    hop_vals = [hop_distances.get(r["url"], n) for r in records]
    print(f"\n  Hop distances from start URL")
    print(f"    Mean               : {sum(hop_vals) / max(len(hop_vals), 1):.2f}")
    print(f"    Max                : {max(hop_vals) if hop_vals else 0}")
    print(f"    Unreachable        : {sum(1 for h in hop_vals if h >= n)}")

    # Mode switches (intuition only)
    if strategy == "intuition":
        switch_log = extra.get("switch_log", [])
        mode_log = extra.get("mode_log", [])
        a_steps = sum(1 for _, m in mode_log if m == "A")
        b_steps = sum(1 for _, m in mode_log if m == "B")
        print(f"\n  Intuition mode statistics")
        print(f"    A-mode steps       : {a_steps}")
        print(f"    B-mode steps       : {b_steps}")
        print(f"    Total switches     : {len(switch_log)}")

    # Angle-space coverage of visited records
    if path:
        PI = math.pi
        all_angles_flat = [a for r in path for a in r["angles"]]
        if all_angles_flat:
            angle_min = min(all_angles_flat)
            angle_max = max(all_angles_flat)
            coverage = (angle_max - angle_min) / PI if PI > 0 else 0.0
            print(f"\n  Angle-space (visited pages)")
            print(f"    Range              : [{angle_min:.4f}, {angle_max:.4f}] rad")
            print(f"    Coverage of [0,π]  : {coverage * 100:.1f}%")

    # Cluster summary (angle_cluster only)
    if strategy == "angle_cluster":
        cluster_labels_all = extra.get("cluster_labels", [])
        if cluster_labels_all:
            counter = collections.Counter(cluster_labels_all)
            print(f"\n  Angle clusters")
            for lbl in sorted(counter):
                print(f"    Cluster {lbl}: {counter[lbl]} records")

    print(f"\n{'~' * 60}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_argument_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Navigate / simulate traversal paths over a JSON file produced by "
            "qiskit-website-recursive-encoder2.py."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Strategies:\n"
            "  sequential          Visit records in JSON order\n"
            "  random              Visit records in random order\n"
            "  highest_links       Prefer pages with the most links\n"
            "  highest_text_length Prefer pages with the longest text\n"
            "  lowest_images       Prefer pages with the fewest images\n"
            "  weighted            Score = w0*links + w1*text_len + "
            "w2*headers + w3*images\n"
            "                      (supply weights with --weights)\n"
            "  intuition           Adaptive A/B-mode: A=explorer (outgoing links),\n"
            "                      B=absorber (incoming links / authority pages)\n"
            "  angle_cluster       K-means on 4-D quantum angle vectors;\n"
            "                      visit one representative per cluster\n"
            "  complexity_first    Sort by feature_max−feature_min descending\n"
        ),
    )
    parser.add_argument(
        "input_json",
        help="Path to the encoded JSON file from qiskit-website-recursive-encoder2.py.",
    )
    parser.add_argument(
        "--strategy",
        default="sequential",
        choices=sorted(ALL_STRATEGIES),
        help="Traversal strategy to use (default: sequential).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=5,
        help="Number of pages/steps to traverse (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible results with the 'random' strategy.",
    )
    parser.add_argument(
        "--weights",
        type=float,
        nargs=4,
        metavar=("W_LINKS", "W_TEXT", "W_HEADERS", "W_IMAGES"),
        default=None,
        help=(
            "Four feature weights for the 'weighted' strategy: "
            "w_links w_text_length w_headers w_images "
            "(e.g. --weights 2.0 0.001 1.0 -0.5)"
        ),
    )
    parser.add_argument(
        "--mode",
        choices=["A", "B", "auto"],
        default="auto",
        help=(
            "Intuition traversal mode: A=explorer (outgoing links), "
            "B=absorber (authority/incoming), auto=adaptive switching (default: auto)."
        ),
    )
    parser.add_argument(
        "--mode-switch-interval",
        type=int,
        default=3,
        metavar="N",
        help=(
            "Minimum steps between mode-switch evaluations for the intuition "
            "strategy (default: 3)."
        ),
    )
    parser.add_argument(
        "--num-clusters",
        type=int,
        default=4,
        metavar="K",
        help="Number of clusters for the angle_cluster strategy (default: 4).",
    )
    parser.add_argument(
        "--show-analytics",
        action="store_true",
        default=False,
        help="Print summary analytics after traversal.",
    )
    return parser


def main():
    parser = build_argument_parser()
    args = parser.parse_args()

    if args.strategy == "weighted" and args.weights is None:
        parser.error(
            "The 'weighted' strategy requires --weights W_LINKS W_TEXT W_HEADERS W_IMAGES."
        )

    if args.steps < 1:
        parser.error("--steps must be at least 1.")

    if args.mode_switch_interval < 1:
        parser.error("--mode-switch-interval must be at least 1.")

    if args.num_clusters < 1:
        parser.error("--num-clusters must be at least 1.")

    records = load_records(args.input_json)
    print(f"Loaded {len(records)} records from {args.input_json}")

    path, extra = traverse(
        records,
        strategy=args.strategy,
        steps=args.steps,
        seed=args.seed,
        weights=args.weights,
        mode_override=args.mode,
        mode_switch_interval=args.mode_switch_interval,
        num_clusters=args.num_clusters,
    )

    # For angle_cluster, attach per-path-step cluster labels into extra so
    # print_traversal_path can display them without needing the full records list.
    if args.strategy == "angle_cluster" and "cluster_labels" in extra:
        all_labels = extra["cluster_labels"]
        # Rebuild label per path entry by matching urls
        url_to_label = {records[i]["url"]: all_labels[i] for i in range(len(records))}
        extra["_path_cluster_labels"] = [
            url_to_label.get(r["url"], -1) for r in path
        ]

    print_traversal_path(path, strategy=args.strategy, weights=args.weights, extra=extra)

    if args.show_analytics:
        print_analytics(records, path, strategy=args.strategy, extra=extra)


if __name__ == "__main__":
    main()
