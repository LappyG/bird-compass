"""Universal simulator adapters for RadicalPy, MolSpin, and QPU circuits."""

from cry4a.adapters.molspin import MolSpinOutputAdapter
from cry4a.adapters.qpu import QPUCircuitSpec, compile_radical_pair_to_qpu, qpu_singlet_yield_from_curve
from cry4a.adapters.radicalpy import RadicalPyAdapter

__all__ = [
    "MolSpinOutputAdapter",
    "QPUCircuitSpec",
    "RadicalPyAdapter",
    "compile_radical_pair_to_qpu",
    "qpu_singlet_yield_from_curve",
]
