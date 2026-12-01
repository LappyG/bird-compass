"""Real FAD(.-)/Trp(.+) hyperfine tensors from the RadicalPy database.

The bundled JSON is a verbatim extract of
``radicalpy/data_files/molecules/{flavin_anion,tryptophan_cation}.json``
(RadicalPy 1.0.9, MIT licence). Tensors are stored in mT and converted to
angular-frequency units with ``1e-3 * GAMMA_E``.

Used by the focused real-tensor M5 slice in ``scripts/run_heavy_campaign.py``;
nothing here changes the synthetic Stage 1/2 benchmarks.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from cry4a.spin import GAMMA_E, HyperfineCoupling, RadicalPair

_DATA_PATH = Path(__file__).resolve().parent / "data" / "radicalpy_fad_trp_tensors.json"
_NUCLEAR_SPIN = {"1H": 0.5, "14N": 1.0, "13C": 0.5, "15N": 0.5}


def load_tensor_database() -> dict[str, dict[str, dict]]:
    """Return ``{molecule: {nucleus: {'element': str, 'hfc': 3x3 list}}}``."""
    return json.loads(_DATA_PATH.read_text(encoding="utf-8"))["molecules"]


def _couplings(
    molecule: str, names: tuple[str, ...], radical: int, database: dict
) -> tuple[HyperfineCoupling, ...]:
    couplings = []
    for name in names:
        entry = database[molecule][name]
        element = entry["element"]
        if element not in _NUCLEAR_SPIN:
            raise ValueError(f"unsupported nucleus element {element!r} for {molecule}:{name}")
        tensor = np.asarray(entry["hfc"], dtype=float) * 1e-3 * GAMMA_E
        couplings.append(
            HyperfineCoupling(radical=radical, tensor=tensor, spin=_NUCLEAR_SPIN[element])
        )
    return tuple(couplings)


def build_real_fad_trp_pair(
    *,
    fad_nuclei: tuple[str, ...] = ("N5", "H25"),
    trp_nuclei: tuple[str, ...] = ("Hbeta1",),
    k_singlet: float = 1.0e6,
    k_triplet: float = 1.0e6,
    r_std: float = 0.0,
    exchange_J: float = 0.0,
    dipolar_D: float = 0.0,
    delta_g: float = 0.0,
    name: str | None = None,
) -> RadicalPair:
    """Build a radical pair with selected real flavin/tryptophan nuclei.

    The default selection keeps the strongest flavin nitrogen (N5), one alpha
    proton (H25) and the strongly coupled tryptophan beta proton (Hbeta1),
    giving a 48-dimensional pair Hilbert space that is small enough for exact
    Liouville-space propagation. Pass more nuclei for sparse solvers.
    """
    database = load_tensor_database()
    hyperfine = _couplings("flavin_anion", fad_nuclei, 0, database) + _couplings(
        "tryptophan_cation", trp_nuclei, 1, database
    )
    label = name or (
        "FAD(.-)/Trp(.+) real tensors "
        f"[FAD {','.join(fad_nuclei)}; Trp {','.join(trp_nuclei)}]"
    )
    return RadicalPair(
        name=label,
        k_singlet=float(k_singlet),
        k_triplet=float(k_triplet),
        hyperfine=hyperfine,
        r_std=float(r_std),
        exchange_J=float(exchange_J),
        dipolar_D=float(dipolar_D),
        delta_g=float(delta_g),
    )


def with_r_std(pair: RadicalPair, r_std: float) -> RadicalPair:
    """Return a copy of ``pair`` with a different singlet-triplet dephasing rate."""
    return replace(pair, r_std=float(r_std))
