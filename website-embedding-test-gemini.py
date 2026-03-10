import argparse
import numpy as np
import json
import sys
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit import qpy
from qiskit.quantum_info import Statevector
#Created with Gemini 3.1 Pro 3/11/2026 - Tsubasa Kato - Inspire Search Corp.
# Dummy website data to encode
# Features: [Load Time (ms), Num Images, Num Scripts, Num Stylesheets]
WEBSITE_FEATURES = [1200.0, 45.0, 12.0, 5.0]

def encode_data(filepath):
    print(f"Original Website Features: {WEBSITE_FEATURES}")
    
    # 1. Pad data to a power of 2 (Required for QRAM/Amplitude encoding)
    n_features = len(WEBSITE_FEATURES)
    n_qubits = int(np.ceil(np.log2(n_features)))
    padded_length = 2**n_qubits
    
    data = np.array(WEBSITE_FEATURES, dtype=float)
    if len(data) < padded_length:
        data = np.pad(data, (0, padded_length - len(data)))
        
    # 2. Normalize data so the sum of squares equals 1 (Valid quantum state)
    norm = np.linalg.norm(data)
    if norm == 0:
        print("Cannot encode an all-zero vector.")
        sys.exit(1)
    normalized_data = data / norm
    
    # 3. Create QRAM-like Amplitude Embedding Circuit
    qc = QuantumCircuit(n_qubits)
    # StatePreparation acts as our QRAM data loader
    state_prep = StatePreparation(normalized_data)
    qc.append(state_prep, range(n_qubits))
    
    # 4. Save circuit to file using Qiskit's native QPY serialization
    qpy_file = f"{filepath}.qpy"
    with open(qpy_file, "wb") as f:
        qpy.dump(qc, f)
        
    # Save the classical norm separately so we can un-normalize during decoding
    meta_file = f"{filepath}_meta.json"
    with open(meta_file, "w") as f:
        json.dump({"norm": float(norm), "n_features": n_features}, f)
        
    print(f"Successfully encoded features into quantum state and saved to '{qpy_file}'")

def decode_data(filepath):
    qpy_file = f"{filepath}.qpy"
    meta_file = f"{filepath}_meta.json"
    
    # 1. Load the quantum circuit from file
    try:
        with open(qpy_file, "rb") as f:
            qc = qpy.load(f)[0]
            
        with open(meta_file, "r") as f:
            meta = json.load(f)
    except FileNotFoundError:
        print(f"Error: Could not find files for base name '{filepath}'")
        sys.exit(1)
        
    # 2. Execute the circuit to retrieve the quantum statevector
    # Note: In a real physical quantum computer, we would have to perform 
    # quantum state tomography here, which is expensive. 
    state = Statevector.from_instruction(qc)
    
    # Extract the probability amplitudes (real parts, since our input was real)
    amplitudes = np.real(state.data)
    
    # 3. Reconstruct the classical data
    reconstructed_data = amplitudes * meta["norm"]
    
    # Strip away the padding to get the original features
    original_features = reconstructed_data[:meta["n_features"]]
    
    # Rounding to 4 decimal places to clean up minor floating point inaccuracies
    cleaned_features = [round(val, 4) for val in original_features]
    
    print(f"Successfully decoded statevector from '{qpy_file}'")
    print(f"Reconstructed Website Features: {cleaned_features}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantum Embedding for Website Features")
    parser.add_argument(
        "--mode", 
        choices=["encode", "decode"], 
        required=True, 
        help="Choose whether to encode data to a file or decode from a file."
    )
    parser.add_argument(
        "--file", 
        type=str, 
        default="website_quantum_data", 
        help="Base filename for the saved quantum data (without extensions)."
    )
    
    args = parser.parse_args()
    
    if args.mode == "encode":
        encode_data(args.file)
    elif args.mode == "decode":
        decode_data(args.file)
