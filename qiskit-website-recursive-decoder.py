"""
qiskit-website-recursive-decoder.py

Decoder for data produced by qiskit-website-recursive-encoder2.py.

The encoder maps 4 page features (num_links, text_length, num_headers,
num_images) through per-page min/max normalization into [0, pi] and encodes
each angle as an RY rotation on a dedicated qubit.

This module reverses that process as far as possible:
  1. Read RY rotation angles from encoded QuantumCircuit instances.
  2. Convert angles back to normalized features in [0, 1] via angle / pi.
  3. Optionally reconstruct raw features when feature_min/feature_max metadata
     are available.
  4. Load decoded vectors into a SimpleQRAM addressable memory abstraction for
     fast URL/address-indexed lookup.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:
    from qiskit import QuantumCircuit
except ImportError:  # allow import without Qiskit for unit testing stubs
    QuantumCircuit = Any  # type: ignore[assignment,misc]

# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class DecodedPage:
    """Holds the decoded feature vectors for a single crawled page."""

    url: str
    """The URL of the page."""

    normalized_features: np.ndarray
    """Feature values rescaled to [0, 1] (angle / pi)."""

    raw_features: Optional[np.ndarray] = None
    """Reconstructed original feature values, if normalization metadata was
    available when decoding."""

    feature_min: Optional[float] = None
    """Minimum feature value used during encoding, if known."""

    feature_max: Optional[float] = None
    """Maximum feature value used during encoding, if known."""


# ---------------------------------------------------------------------------
# QRAM abstraction
# ---------------------------------------------------------------------------

class SimpleQRAM:
    """Classical stand-in for a QRAM-style indexed memory.

    Stores decoded feature vectors by integer address and maintains bidirectional
    URL <-> address maps so higher-level quantum experiments can prepare address
    registers separately.

    Example
    -------
    >>> qram = SimpleQRAM()
    >>> qram.write(0, "https://example.com", np.array([0.1, 0.9, 0.0, 0.5]))
    >>> qram.read(0)
    array([0.1, 0.9, 0. , 0.5])
    >>> qram.read_by_url("https://example.com")
    array([0.1, 0.9, 0. , 0.5])
    """

    def __init__(self) -> None:
        self._memory: Dict[int, np.ndarray] = {}
        self._url_to_address: Dict[str, int] = {}
        self._address_to_url: Dict[int, str] = {}

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def write(self, address: int, url: str, data: np.ndarray) -> None:
        """Store *data* at *address* and register the *url* mapping."""
        self._memory[address] = np.array(data, dtype=float)
        self._url_to_address[url] = address
        self._address_to_url[address] = url

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def read(self, address: int) -> np.ndarray:
        """Return the feature vector stored at integer *address*.

        Raises
        ------
        KeyError
            If *address* has not been written.
        """
        return self._memory[address]

    def read_by_url(self, url: str) -> np.ndarray:
        """Return the feature vector associated with *url*.

        Raises
        ------
        KeyError
            If *url* has not been loaded into QRAM.
        """
        return self._memory[self._url_to_address[url]]

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._memory)

    def __contains__(self, item: object) -> bool:
        if isinstance(item, int):
            return item in self._memory
        if isinstance(item, str):
            return item in self._url_to_address
        return False

    def items(self):
        """Iterate over (address, url, vector) tuples in address order."""
        for address in sorted(self._memory.keys()):
            yield address, self._address_to_url[address], self._memory[address]

    def addresses(self) -> List[int]:
        """Return all stored addresses in sorted order."""
        return sorted(self._memory.keys())

    def urls(self) -> List[str]:
        """Return all stored URLs."""
        return list(self._url_to_address.keys())


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------

class RecursiveQuantumDecoder:
    """Decoder for circuits produced by RecursiveQuantumEncoder.

    The encoder in qiskit-website-recursive-encoder2.py applies per-page
    min/max normalization and then encodes each normalized feature as an RY
    rotation::

        angle_i = (feature_i - feature_min) / (feature_max - feature_min) * pi
        circuit.ry(angle_i, qubit_i)

    This class reverses the process:
    * Extract RY angles from each qubit.
    * Divide by pi to recover normalized values in [0, 1].
    * Optionally multiply back by (feature_max - feature_min) and add
      feature_min to reconstruct approximate raw feature values.

    Attributes
    ----------
    qram : SimpleQRAM
        The QRAM instance populated by :meth:`load_into_qram`.
    decoded_data : dict
        Mapping of URL to :class:`DecodedPage` populated by each
        :meth:`decode_page` call.
    """

    def __init__(self) -> None:
        self.qram: SimpleQRAM = SimpleQRAM()
        self.decoded_data: Dict[str, DecodedPage] = {}

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def decode_angles_from_circuit(circuit: QuantumCircuit) -> np.ndarray:
        """Extract RY rotation angles from *circuit* in qubit order.

        Only ``ry`` instructions are considered. Qubits with no ``ry``
        instruction retain an angle of 0.

        Parameters
        ----------
        circuit:
            An encoded :class:`~qiskit.circuit.QuantumCircuit`.

        Returns
        -------
        np.ndarray
            Shape ``(circuit.num_qubits,)`` – one angle per qubit.
        """
        angles: List[float] = [0.0] * circuit.num_qubits
        for item in circuit.data:
            operation = item.operation
            qargs = item.qubits
            if operation.name == "ry":
                angle = float(operation.params[0])
                qubit_index = circuit.find_bit(qargs[0]).index
                angles[qubit_index] = angle
        return np.array(angles, dtype=float)

    @staticmethod
    def angles_to_normalized_features(angles: np.ndarray) -> np.ndarray:
        """Convert RY angles (in radians) to normalized feature values.

        Uses the inverse of the encoder's mapping: ``normalized = angle / pi``.
        Values are clipped to ``[0, 1]`` to guard against floating-point noise.

        Parameters
        ----------
        angles:
            Array of rotation angles in ``[0, pi]``.

        Returns
        -------
        np.ndarray
            Normalized feature values in ``[0, 1]``.
        """
        return np.clip(angles / np.pi, 0.0, 1.0)

    @staticmethod
    def denormalize_features(
        normalized_features: np.ndarray,
        feature_min: float,
        feature_max: float,
    ) -> np.ndarray:
        """Reconstruct raw feature values from normalized features.

        Applies the inverse affine transform used by the encoder::

            raw = normalized * (feature_max - feature_min) + feature_min

        If ``feature_max == feature_min`` the range is zero, so all features
        are returned as ``feature_min``.

        Parameters
        ----------
        normalized_features:
            Values in ``[0, 1]``.
        feature_min:
            Minimum value used when encoding.
        feature_max:
            Maximum value used when encoding.

        Returns
        -------
        np.ndarray
            Reconstructed raw feature values.
        """
        if feature_max - feature_min == 0:
            return np.full_like(normalized_features, fill_value=feature_min, dtype=float)
        return normalized_features * (feature_max - feature_min) + feature_min

    # ------------------------------------------------------------------
    # Core decode
    # ------------------------------------------------------------------

    def decode_page(
        self,
        url: str,
        circuit: QuantumCircuit,
        feature_min: Optional[float] = None,
        feature_max: Optional[float] = None,
    ) -> DecodedPage:
        """Decode a single page circuit into a :class:`DecodedPage`.

        The result is also cached in :attr:`decoded_data` under *url*.

        Parameters
        ----------
        url:
            The URL this circuit was encoded from.
        circuit:
            The encoded :class:`~qiskit.circuit.QuantumCircuit`.
        feature_min:
            Optional minimum feature value used during encoding.  When
            provided together with *feature_max*, raw features are
            reconstructed.
        feature_max:
            Optional maximum feature value used during encoding.

        Returns
        -------
        DecodedPage
        """
        angles = self.decode_angles_from_circuit(circuit)
        normalized = self.angles_to_normalized_features(angles)

        raw_features: Optional[np.ndarray] = None
        if feature_min is not None and feature_max is not None:
            raw_features = self.denormalize_features(normalized, feature_min, feature_max)

        decoded = DecodedPage(
            url=url,
            normalized_features=normalized,
            raw_features=raw_features,
            feature_min=feature_min,
            feature_max=feature_max,
        )
        self.decoded_data[url] = decoded
        return decoded

    # ------------------------------------------------------------------
    # Bulk load
    # ------------------------------------------------------------------

    def load_into_qram(
        self,
        crawled_data: Dict[str, Dict[str, Any]],
        use_raw_if_available: bool = False,
    ) -> SimpleQRAM:
        """Decode all entries in *crawled_data* and load them into QRAM.

        *crawled_data* should be shaped like the ``crawled_data`` dict produced
        by ``RecursiveQuantumEncoder``::

            {
                url: {
                    "circuit": QuantumCircuit,        # required
                    "features": np.ndarray,           # optional (ignored here)
                    "feature_min": float,             # optional
                    "feature_max": float,             # optional
                }
            }

        Integer addresses are assigned in iteration order starting from 0.
        A fresh :class:`SimpleQRAM` instance is created and stored in
        :attr:`qram`.

        Parameters
        ----------
        crawled_data:
            Mapping of URL to payload dict as described above.
        use_raw_if_available:
            When ``True`` and normalization metadata is present, store the
            reconstructed raw feature vector instead of the normalized one.

        Returns
        -------
        SimpleQRAM
            The populated QRAM (also accessible via :attr:`qram`).
        """
        self.qram = SimpleQRAM()

        for address, (url, payload) in enumerate(crawled_data.items()):
            circuit = payload["circuit"]
            feature_min = payload.get("feature_min")
            feature_max = payload.get("feature_max")

            decoded = self.decode_page(
                url=url,
                circuit=circuit,
                feature_min=feature_min,
                feature_max=feature_max,
            )

            if use_raw_if_available and decoded.raw_features is not None:
                vector = decoded.raw_features
            else:
                vector = decoded.normalized_features

            self.qram.write(address, url, vector)

        return self.qram

    # ------------------------------------------------------------------
    # Convenience lookup
    # ------------------------------------------------------------------

    def query_qram_by_url(self, url: str) -> np.ndarray:
        """Look up the QRAM entry for *url*.

        Returns
        -------
        np.ndarray
            The stored feature vector.

        Raises
        ------
        KeyError
            If *url* is not in QRAM.
        """
        return self.qram.read_by_url(url)

    def query_qram_by_address(self, address: int) -> np.ndarray:
        """Look up the QRAM entry at integer *address*.

        Returns
        -------
        np.ndarray
            The stored feature vector.

        Raises
        ------
        KeyError
            If *address* is not in QRAM.
        """
        return self.qram.read(address)


# ---------------------------------------------------------------------------
# Example / __main__
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Demonstrate decoding encoder output and loading it into QRAM.
    # Builds a small synthetic crawled_data dict (the kind that
    # RecursiveQuantumEncoder produces) and shows how to decode it with
    # RecursiveQuantumDecoder.

    from qiskit import QuantumCircuit as QC  # noqa: F811

    # ------------------------------------------------------------------
    # Build synthetic encoder output
    # (replicates what RecursiveQuantumEncoder.encode_to_circuit does)
    # ------------------------------------------------------------------
    def make_circuit(raw_features):
        feature_min = float(np.min(raw_features))
        feature_max = float(np.max(raw_features))
        if feature_max - feature_min == 0:
            angles = np.zeros_like(raw_features, dtype=float)
        else:
            angles = (raw_features - feature_min) / (feature_max - feature_min) * np.pi
        qc = QC(len(angles))
        for i, angle in enumerate(angles):
            qc.ry(angle, i)
        return qc, feature_min, feature_max

    # Simulate three pages with known features [num_links, text_length,
    # num_headers, num_images]
    pages = {
        "https://example.com/":        np.array([10.0,  500.0, 3.0,  2.0]),
        "https://example.com/about":   np.array([5.0,   200.0, 1.0,  0.0]),
        "https://example.com/contact": np.array([3.0,   100.0, 2.0,  1.0]),
    }

    crawled_data: Dict[str, Dict[str, Any]] = {}
    for url, raw in pages.items():
        qc, fmin, fmax = make_circuit(raw)
        crawled_data[url] = {
            "features":    raw,
            "feature_min": fmin,
            "feature_max": fmax,
            "circuit":     qc,
        }

    # ------------------------------------------------------------------
    # Decode and load into QRAM
    # ------------------------------------------------------------------
    decoder = RecursiveQuantumDecoder()
    qram = decoder.load_into_qram(crawled_data, use_raw_if_available=True)

    print("=== QRAM contents ===")
    feature_names = ["num_links", "text_length", "num_headers", "num_images"]
    for addr, url, vector in qram.items():
        print(f"\nAddress {addr}: {url}")
        for name, val in zip(feature_names, vector):
            print(f"  {name:>15}: {val:.4f}")

    # ------------------------------------------------------------------
    # Demonstrate lookup
    # ------------------------------------------------------------------
    print("\n=== Lookup by URL ===")
    target = "https://example.com/about"
    vec = decoder.query_qram_by_url(target)
    print(f"URL  : {target}")
    print(f"Vector (raw reconstructed): {vec}")

    print("\n=== Lookup by address ===")
    vec2 = decoder.query_qram_by_address(0)
    print(f"Address 0 vector: {vec2}")

    # ------------------------------------------------------------------
    # Show normalized features (without metadata)
    # ------------------------------------------------------------------
    print("\n=== Normalized features (no metadata) ===")
    decoder2 = RecursiveQuantumDecoder()
    # Strip metadata to show graceful fallback
    crawled_no_meta = {
        url: {"circuit": payload["circuit"]}
        for url, payload in crawled_data.items()
    }
    decoder2.load_into_qram(crawled_no_meta)
    for addr, url, vector in decoder2.qram.items():
        print(f"Address {addr} ({url}): normalized={np.round(vector, 4)}")
