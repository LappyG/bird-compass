"""Reduced radical-pair simulator for Cry4a mechanism identifiability (v0.1).

Import from the submodules directly, e.g.::

    from cry4a.mechanisms import build_mechanism
    from cry4a.simulate import run_simulation

Nothing is re-exported here: importing cry4a.simulate from this file would make
``python -m cry4a.simulate`` execute the module twice.
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
