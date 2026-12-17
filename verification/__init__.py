"""Independent scientific verification suite for the BioSignal Analysis Suite.

This package deliberately does not import the application package for levels 1
and 2.  It reads the immutable evidence produced by earlier runs, recomputes
the scientific quantities with separate implementations, and records
provenance, expected values, tolerances, and findings.

Run the full suite with::

    python -m verification --level all

The package is intentionally outside ``biosig`` so that verification code is
not shipped as part of the analysis runtime.
"""

from __future__ import annotations

__version__ = "1.0.0"

