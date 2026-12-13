"""`chemverify`: exact, programmatic checks for chemical-engineering answers (SPEC §5.3, F1-02).

Unit conversion (gauge/absolute pressure, temperature vs temperature difference, molar/mass
basis), element balances and stoichiometry, and mixer/splitter/single-reaction balances.
It imports nothing from the rest of `cheme_slm`, so it can become a standalone package.
Failures raise `ChemVerifyError` with a machine-readable `code`.
"""
