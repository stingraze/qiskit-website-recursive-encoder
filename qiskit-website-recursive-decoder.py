"""
qiskit-website-recursive-decoder.py
====================================
Reverses the angle-encoding scheme from qiskit-website-recursive-encoder2.py
and loads decoded feature vectors into a QRAM-style addressable memory for
fast lookup.

Encoder logic (qiskit-website-recursive-encoder2.py):
    feature_min = np.min(raw_features)
    feature_max = np.max(raw_features)
    if feature_max - feature_min == 0:
        angles = np.zeros_like(raw_features)
    else:
        angles = (raw_features - feature_min) / (feature_max - feature_min) * pi

Reverse (decoder):
    if feature_max - feature_min == 0:
        raw_features = full(len(angles), fill_value=feature_min)
    else:
        raw_features = (angles / pi) * (feature_max - feature_min) + feature_min

Note:
    The encoder stores only compact numeric page features:
        [num_links, text_length, num_headers, num_images]
    Decoding therefore reconstructs the *feature representation* of a page,
    not the original HTML/content.

Usage (CLI):
    python qiskit-website-recursive-decoder.py encoded_records.json
    python qiskit-website-recursive-decoder.py encoded_records.json gpu
    python qiskit-website-recursive-decoder.py encoded_records.json cpu
"""

import json
import math
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

# ---------------------------------------------------------------------------
# Optional GPU backend
# ---------------------------------------------------------------------------
try:
    import cupy as cp

    HAS_CUPY = True
except Exception:
    cp = None
    HAS_CUPY = False

# Optional Qiskit import (not required for decoding, but kept for compatibility)
try:
    from qiskit import QuantumCircuit  # noqa: F401
except Exception:
    QuantumCircuit = None

# Feature names used by the encoder (in order)
FEATURE_NAMES = ["num_links", "text_length", "num_headers", "num_images"]

ArrayLike = Union[Sequence[float], np.ndarray]


# ---------------------------------------------------------------------------
# Backend helpers
# ---------------------------------------------------------------------------

def get_array_backend(backend: str = "auto"):
    """
    Return the array module to use.

    Parameters
    ----------
    backend : str
        ``"cpu"``  → NumPy
        ``"gpu"``  → CuPy (raises RuntimeError if unavailable)
        ``"auto"`` → CuPy when available, else NumPy
    """
    normalized = backend.lower()
    if normalized == "cpu":
        return np
    if normalized == "gpu":
        if not HAS_CUPY:
            raise RuntimeError(
                "GPU backend requested, but CuPy is not installed. "
                "Install it with: pip install cupy"
            )
        return cp
    if normalized == "auto":
        return cp if HAS_CUPY else np
    raise ValueError(f"Unsupported backend '{backend}'. Choose 'cpu', 'gpu', or 'auto'.")


def to_numpy(array: Any) -> np.ndarray:
    """Convert any backend array (CuPy or NumPy) to a NumPy ndarray."""
    if HAS_CUPY and cp is not None and isinstance(array, cp.ndarray):
        return cp.asnumpy(array)
    return np.asarray(array)


# ---------------------------------------------------------------------------
# Data class for a decoded website record
# ---------------------------------------------------------------------------

@dataclass
class DecodedWebsiteRecord:
    """
    Holds the decoded feature vector for one crawled URL.

    Attributes
    ----------
    url : str
        The crawled URL.
    decoded_features : np.ndarray
        Reconstructed raw feature vector (float32).
        Columns: [num_links, text_length, num_headers, num_images]
    feature_min : float
        Minimum feature value used during encoding.
    feature_max : float
        Maximum feature value used during encoding.
    angles : np.ndarray
        Angle-encoded values (float32).
    original_features : np.ndarray or None
        Original feature vector as stored by the encoder, if available.
    """

    url: str
    decoded_features: np.ndarray
    feature_min: float
    feature_max: float
    angles: np.ndarray
    original_features: Optional[np.ndarray] = None

    def as_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary (JSON-friendly)."""
        result: Dict[str, Any] = {
            "url": self.url,
            "decoded_features": self.decoded_features.tolist(),
            "feature_names": FEATURE_NAMES,
            "feature_min": self.feature_min,
            "feature_max": self.feature_max,
            "angles": self.angles.tolist(),
        }
        if self.original_features is not None:
            result["original_features"] = self.original_features.tolist()
        return result

    def as_named_features(self) -> Dict[str, float]:
        """Return decoded features as a human-readable {name: value} dict."""
        return {
            name: float(self.decoded_features[i])
            for i, name in enumerate(FEATURE_NAMES)
            if i < len(self.decoded_features)
        }


# ---------------------------------------------------------------------------
# Core decoder
# ---------------------------------------------------------------------------

class AngleEncodingDecoder:
    """
    Reverses the angle-encoding scheme used in
    qiskit-website-recursive-encoder2.py.
    """

    @staticmethod
    def decode_angles(
        angles: ArrayLike,
        feature_min: float,
        feature_max: float,
        backend: str = "cpu",
    ):
        """
        Reverse the angle encoding back to raw feature values.

        Parameters
        ----------
        angles : array-like
            Angle values in radians produced by the encoder.
        feature_min : float
            Minimum raw feature value used when encoding.
        feature_max : float
            Maximum raw feature value used when encoding.
        backend : str
            Array backend: ``"cpu"``, ``"gpu"``, or ``"auto"``.

        Returns
        -------
        ndarray (float32) on the selected backend.
        """
        xp = get_array_backend(backend)
        dtype = xp.float32
        angles_arr = xp.asarray(angles, dtype=dtype)

        if feature_max - feature_min == 0:
            # Encoder emitted all-zero angles; every feature equals feature_min.
            return xp.full(angles_arr.shape, fill_value=feature_min, dtype=dtype)

        normalized = angles_arr / math.pi
        decoded = normalized * (feature_max - feature_min) + feature_min
        return decoded

    @staticmethod
    def decode_from_metadata(
        *,
        url: str,
        angles: ArrayLike,
        feature_min: float,
        feature_max: float,
        original_features: Optional[ArrayLike] = None,
        backend: str = "cpu",
    ) -> "DecodedWebsiteRecord":
        """
        Decode a single set of angles + normalisation metadata into a
        :class:`DecodedWebsiteRecord`.
        """
        decoded = AngleEncodingDecoder.decode_angles(
            angles=angles,
            feature_min=feature_min,
            feature_max=feature_max,
            backend=backend,
        )

        return DecodedWebsiteRecord(
            url=url,
            decoded_features=to_numpy(decoded).astype(np.float32),
            feature_min=float(feature_min),
            feature_max=float(feature_max),
            angles=np.asarray(to_numpy(angles), dtype=np.float32),
            original_features=(
                None
                if original_features is None
                else np.asarray(original_features, dtype=np.float32)
            ),
        )

    @staticmethod
    def decode_record(
        record: Dict[str, Any],
        backend: str = "cpu",
    ) -> "DecodedWebsiteRecord":
        """
        Decode a single encoded record dictionary.

        The dictionary must contain: ``url``, ``angles``,
        ``feature_min``, ``feature_max``.  An optional ``features`` key
        is preserved as ``original_features``.
        """
        required = ["url", "angles", "feature_min", "feature_max"]
        missing = [k for k in required if k not in record]
        if missing:
            raise KeyError(f"Encoded record missing required fields: {missing}")

        return AngleEncodingDecoder.decode_from_metadata(
            url=record["url"],
            angles=record["angles"],
            feature_min=float(record["feature_min"]),
            feature_max=float(record["feature_max"]),
            original_features=record.get("features"),
            backend=backend,
        )

    @staticmethod
    def decode_records(
        records: Sequence[Dict[str, Any]],
        backend: str = "cpu",
    ) -> List["DecodedWebsiteRecord"]:
        """Decode a list of encoded record dictionaries."""
        return [
            AngleEncodingDecoder.decode_record(r, backend=backend) for r in records
        ]

    @staticmethod
    def decode_circuit_metadata_bundle(
        crawled_data: Dict[str, Dict[str, Any]],
        backend: str = "cpu",
    ) -> List["DecodedWebsiteRecord"]:
        """
        Decode directly from the in-memory ``crawled_data`` structure
        produced by :class:`RecursiveQuantumEncoder` in
        ``qiskit-website-recursive-encoder2.py``.

        Expected per-URL structure::

            {
                'features': np.ndarray,
                'feature_min': float,
                'feature_max': float,
                'angles': np.ndarray,
                'circuit': QuantumCircuit,
            }
        """
        decoded_records: List[DecodedWebsiteRecord] = []
        for url, payload in crawled_data.items():
            decoded_records.append(
                AngleEncodingDecoder.decode_from_metadata(
                    url=url,
                    angles=payload["angles"],
                    feature_min=float(payload["feature_min"]),
                    feature_max=float(payload["feature_max"]),
                    original_features=payload.get("features"),
                    backend=backend,
                )
            )
        return decoded_records


# ---------------------------------------------------------------------------
# QRAM-style addressable memory
# ---------------------------------------------------------------------------

class QRAMStyleMemory:
    """
    Classical high-performance simulation of QRAM-style addressable memory.

    URLs are assigned stable integer addresses; decoded feature vectors are
    stored in a contiguous matrix for fast batch retrieval.

    Supports:
    - lookup by URL → O(1) dict lookup + O(1) array index
    - lookup by integer address → O(1) array index
    - batch lookup by multiple URLs or addresses (vectorised)
    - nearest-neighbour search over decoded feature vectors
    - CPU (NumPy) and GPU (CuPy) backends

    Parameters
    ----------
    vector_dim : int
        Dimensionality of each decoded feature vector.
    backend : str
        ``"cpu"``, ``"gpu"``, or ``"auto"``.
    """

    def __init__(self, vector_dim: int, backend: str = "auto"):
        self.backend = backend
        self.xp = get_array_backend(backend)
        self.vector_dim = vector_dim

        self.url_to_address: Dict[str, int] = {}
        self.address_to_url: List[str] = []
        self.memory = self.xp.zeros((0, vector_dim), dtype=self.xp.float32)

    # ------------------------------------------------------------------
    # Building the memory
    # ------------------------------------------------------------------

    def build(self, decoded_records: Sequence[DecodedWebsiteRecord]) -> None:
        """
        Populate the memory from a sequence of decoded records.
        Addresses are assigned in iteration order (0, 1, 2, …).
        """
        self.url_to_address = {}
        self.address_to_url = []

        if not decoded_records:
            self.memory = self.xp.zeros((0, self.vector_dim), dtype=self.xp.float32)
            return

        rows: List[np.ndarray] = []
        for address, record in enumerate(decoded_records):
            vec = np.asarray(record.decoded_features, dtype=np.float32)
            if vec.shape[0] != self.vector_dim:
                raise ValueError(
                    f"Vector dimension mismatch for '{record.url}': "
                    f"expected {self.vector_dim}, got {vec.shape[0]}"
                )
            self.url_to_address[record.url] = address
            self.address_to_url.append(record.url)
            rows.append(vec)

        matrix = np.stack(rows, axis=0).astype(np.float32)
        self.memory = self.xp.asarray(matrix)

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.address_to_url)

    def has_url(self, url: str) -> bool:
        """Return True if the URL is stored in memory."""
        return url in self.url_to_address

    def get_address(self, url: str) -> int:
        """Return the integer address assigned to *url*."""
        return self.url_to_address[url]

    def get_url(self, address: int) -> str:
        """Return the URL at *address*."""
        return self.address_to_url[address]

    def lookup_by_address(self, address: int):
        """Return the decoded feature vector at *address* (backend array)."""
        return self.memory[address]

    def lookup_by_url(self, url: str):
        """Return the decoded feature vector for *url* (backend array)."""
        return self.memory[self.get_address(url)]

    def batch_lookup_by_addresses(self, addresses: Sequence[int]):
        """Return a matrix of feature vectors for the given addresses."""
        idx = self.xp.asarray(addresses, dtype=self.xp.int32)
        return self.memory[idx]

    def batch_lookup_by_urls(self, urls: Sequence[str]):
        """Return a matrix of feature vectors for the given URLs."""
        indices = [self.url_to_address[u] for u in urls]
        return self.batch_lookup_by_addresses(indices)

    def nearest_neighbor(self, query_vector: ArrayLike) -> Dict[str, Any]:
        """
        Find the stored record whose decoded feature vector is closest
        to *query_vector* (Euclidean distance).

        Useful for content-addressable / associative retrieval.

        Returns
        -------
        dict with keys: ``address``, ``url``, ``distance``, ``vector``
        """
        if len(self.address_to_url) == 0:
            raise ValueError("Memory is empty; cannot perform nearest-neighbour search.")

        query = self.xp.asarray(query_vector, dtype=self.xp.float32)
        if query.shape[0] != self.vector_dim:
            raise ValueError(
                f"Query dimension mismatch: expected {self.vector_dim}, got {query.shape[0]}"
            )

        diffs = self.memory - query
        dists = self.xp.sum(diffs * diffs, axis=1)
        best_idx = int(to_numpy(self.xp.argmin(dists)))
        best_dist = float(to_numpy(dists[best_idx]))

        return {
            "address": best_idx,
            "url": self.address_to_url[best_idx],
            "distance": best_dist,
            "vector": to_numpy(self.memory[best_idx]).astype(np.float32),
        }

    def export_layout(self) -> Dict[str, Any]:
        """Return a JSON-serialisable summary of the memory layout."""
        return {
            "vector_dim": self.vector_dim,
            "backend": self.backend,
            "size": len(self.address_to_url),
            "address_map": {
                str(addr): url for addr, url in enumerate(self.address_to_url)
            },
        }


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------

def decode_website_function(
    url: str,
    encoded_payload_by_url: Dict[str, Dict[str, Any]],
    backend: str = "cpu",
) -> Dict[str, Any]:
    """
    Decode the website feature representation for a single *url*.

    This is the high-level "decode the website" interface: given the mapping
    of URL → encoded payload (as stored in ``RecursiveQuantumEncoder.crawled_data``
    or loaded from JSON), it returns the decoded feature dictionary for the
    requested URL.

    Note
    ----
    Decoding reconstructs the *numeric feature representation* of the page
    (num_links, text_length, num_headers, num_images), not the original HTML.

    Parameters
    ----------
    url : str
        The URL to decode.
    encoded_payload_by_url : dict
        Mapping of ``url`` → payload dict.  Each payload must contain
        ``angles``, ``feature_min``, ``feature_max``.
    backend : str
        Array backend to use during computation.

    Returns
    -------
    dict
        Contains ``url``, ``address`` (0 for single-URL calls), and
        ``decoded_features`` as a named dict.
    """
    if url not in encoded_payload_by_url:
        raise KeyError(f"URL not found in encoded payload: {url!r}")

    payload = dict(encoded_payload_by_url[url])
    payload["url"] = url
    record = AngleEncodingDecoder.decode_record(payload, backend=backend)
    result = record.as_dict()
    result["named_features"] = record.as_named_features()
    return result


def build_qram_from_encoded_records(
    encoded_records: Sequence[Dict[str, Any]],
    backend: str = "auto",
) -> Dict[str, Any]:
    """
    Decode encoded records and build a :class:`QRAMStyleMemory`.

    Returns
    -------
    dict
        ``decoded_records``: list of :class:`DecodedWebsiteRecord`
        ``qram``: populated :class:`QRAMStyleMemory` (or None if empty)
    """
    decoded_records = AngleEncodingDecoder.decode_records(encoded_records, backend=backend)

    if not decoded_records:
        return {"decoded_records": [], "qram": None}

    vector_dim = len(decoded_records[0].decoded_features)
    qram = QRAMStyleMemory(vector_dim=vector_dim, backend=backend)
    qram.build(decoded_records)

    return {"decoded_records": decoded_records, "qram": qram}


def decode_websites_from_encoded_records(
    encoded_records: Sequence[Dict[str, Any]],
    backend: str = "cpu",
) -> List[Dict[str, Any]]:
    """
    Decode a batch of encoded website records into plain dictionaries.

    Returns
    -------
    list of dict
        Each dict is the JSON-friendly representation of one
        :class:`DecodedWebsiteRecord`.
    """
    decoded = AngleEncodingDecoder.decode_records(encoded_records, backend=backend)
    return [r.as_dict() for r in decoded]


# ---------------------------------------------------------------------------
# JSON I/O helpers
# ---------------------------------------------------------------------------

def load_encoded_records_from_json(json_path: str) -> List[Dict[str, Any]]:
    """
    Load a list of encoded website records from a JSON file.

    Expected JSON structure::

        [
          {
            "url": "https://example.com",
            "angles": [0.0, 3.14, 1.57, 0.78],
            "feature_min": 5.0,
            "feature_max": 200.0,
            "features": [5, 200, 10, 8]    // optional
          },
          ...
        ]
    """
    with open(json_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, list):
        raise ValueError(
            f"Encoded JSON at {json_path!r} must be a list of encoded website records."
        )
    return payload


def save_decoded_records_to_json(
    decoded_records: Sequence[DecodedWebsiteRecord],
    json_path: str,
) -> None:
    """Serialise decoded records to a JSON file."""
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump([r.as_dict() for r in decoded_records], fh, ensure_ascii=False, indent=2)


def save_encoded_records_to_json(
    encoded_records: Sequence[Dict[str, Any]],
    json_path: str,
) -> None:
    """Serialise encoded records (as produced by the encoder) to a JSON file."""

    def _serialise(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        raise TypeError(f"Object of type {type(obj)} is not JSON serialisable")

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(list(encoded_records), fh, default=_serialise, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# CLI demo entrypoint
# ---------------------------------------------------------------------------

def _demo() -> None:
    """
    Minimal CLI demo.

    Usage
    -----
    python qiskit-website-recursive-decoder.py <encoded_records.json> [cpu|gpu|auto]

    The JSON file should contain a list of encoded website records as produced
    by save_encoded_records_to_json() or manually assembled from
    RecursiveQuantumEncoder.crawled_data.
    """
    if len(sys.argv) < 2:
        print(
            "Usage: python qiskit-website-recursive-decoder.py "
            "<encoded_records.json> [cpu|gpu|auto]"
        )
        sys.exit(1)

    json_path = sys.argv[1]
    backend = sys.argv[2] if len(sys.argv) > 2 else "auto"

    print(f"Loading encoded records from: {json_path}")
    print(f"Backend: {backend}  (CuPy available: {HAS_CUPY})")

    encoded_records = load_encoded_records_from_json(json_path)
    print(f"Loaded {len(encoded_records)} encoded record(s).")

    if not encoded_records:
        print("No records to decode.")
        return

    # Decode all records
    decoded_records = AngleEncodingDecoder.decode_records(encoded_records, backend=backend)
    print(f"\nDecoded {len(decoded_records)} website feature record(s).")

    # Build QRAM
    vector_dim = len(decoded_records[0].decoded_features)
    qram = QRAMStyleMemory(vector_dim=vector_dim, backend=backend)
    qram.build(decoded_records)

    print("\nQRAM layout:")
    print(json.dumps(qram.export_layout(), ensure_ascii=False, indent=2))

    # Show first decoded record
    first = decoded_records[0]
    print("\nFirst decoded website:")
    print(json.dumps(first.as_dict(), ensure_ascii=False, indent=2))
    print("\nNamed features:")
    print(json.dumps(first.as_named_features(), ensure_ascii=False, indent=2))

    # Lookup by URL
    print(f"\nLookup by URL ({first.url!r}):")
    vec = qram.lookup_by_url(first.url)
    print(to_numpy(vec).tolist())

    # Nearest-neighbour self-query
    print("\nNearest-neighbour self-query:")
    nn = qram.nearest_neighbor(first.decoded_features)
    print(
        json.dumps(
            {
                "address": nn["address"],
                "url": nn["url"],
                "distance": nn["distance"],
                "vector": nn["vector"].tolist(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    # decode_website_function demo
    print(f"\ndecode_website_function({first.url!r}):")
    by_url_payload = {r["url"]: r for r in encoded_records}
    website_info = decode_website_function(first.url, by_url_payload, backend=backend)
    print(json.dumps(website_info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _demo()
