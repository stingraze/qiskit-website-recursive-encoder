"""qiskit-navigator.py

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
  sequential       – visit records in the order they appear in the JSON
  random           – pick the next record at random (without replacement)
  highest_links    – always pick the unvisited record with the most links
  highest_text_length – pick the unvisited record with the longest text
  lowest_images    – pick the unvisited record with the fewest images
  weighted         – score each unvisited record with a dot product of
                     user-supplied weights and the raw feature vector,
                     then pick the highest scorer

Usage examples
  python qiskit-navigator.py encoded_records.json --strategy sequential --steps 5
  python qiskit-navigator.py encoded_records.json --strategy random --steps 10 --seed 42
  python qiskit-navigator.py encoded_records.json --strategy highest_links --steps 5
  python qiskit-navigator.py encoded_records.json --strategy weighted \\
      --steps 8 --weights 2.0 0.001 1.0 -0.5
"""

import argparse
import json
import random
import sys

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
# Scoring helpers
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
ALL_STRATEGIES = {"sequential", "random"} | GREEDY_STRATEGIES


def traverse(records, strategy, steps, seed=None, weights=None):
    """Simulate path traversal and return the ordered list of visited records.

    Parameters
    ----------
    records  : list of validated record dicts
    strategy : one of ALL_STRATEGIES
    steps    : maximum number of records to visit (clamped to len(records))
    seed     : optional int seed for the random strategy
    weights  : list of 4 floats used by the weighted strategy

    Returns
    -------
    list of record dicts in the order they were visited
    """
    if strategy not in ALL_STRATEGIES:
        sys.exit(
            f"Error: Unknown strategy {strategy!r}. "
            f"Valid options: {sorted(ALL_STRATEGIES)}"
        )

    steps = min(steps, len(records))

    if strategy == "sequential":
        return list(records[:steps])

    if strategy == "random":
        rng = random.Random(seed)
        pool = list(records)
        rng.shuffle(pool)
        return pool[:steps]

    # Greedy strategies – pick the best unvisited record at each step
    remaining = list(records)
    path = []
    for _ in range(steps):
        if not remaining:
            break
        best_idx = pick_best(remaining, strategy, weights)
        path.append(remaining.pop(best_idx))
    return path


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def print_traversal_path(path, strategy, weights=None):
    """Print the traversal path in a readable format."""
    print(f"\n{'=' * 60}")
    print(f"  Traversal strategy : {strategy}")
    if strategy == "weighted" and weights:
        weight_str = ", ".join(
            f"{name}={w}" for name, w in zip(FEATURE_NAMES, weights)
        )
        print(f"  Weights            : {weight_str}")
    print(f"  Steps visited      : {len(path)}")
    print(f"{'=' * 60}")

    for step, record in enumerate(path, start=1):
        f = record["features"]
        url = record["url"]
        print(f"\n  Step {step:>3} | {url}")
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

    records = load_records(args.input_json)
    print(f"Loaded {len(records)} records from {args.input_json}")

    path = traverse(
        records,
        strategy=args.strategy,
        steps=args.steps,
        seed=args.seed,
        weights=args.weights,
    )

    print_traversal_path(path, strategy=args.strategy, weights=args.weights)


if __name__ == "__main__":
    main()
