"""Structured errors for `chemverify`."""

from __future__ import annotations

CODES = (
    "bad_unit",
    "dimension_mismatch",
    "missing_basis",
    "basis_mismatch",
    "bad_formula",
    "bad_reaction",
    "unknown_element",
    "inconsistent",
    "infeasible",
)


class ChemVerifyError(ValueError):
    """A verification failure with a machine-readable ``code`` (one of `CODES`)."""

    def __init__(self, code: str, message: str):
        if code not in CODES:
            raise ValueError(f"unknown chemverify error code {code!r}")
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}
