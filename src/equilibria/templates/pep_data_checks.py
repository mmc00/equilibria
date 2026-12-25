"""What the SAM of a PEP model must satisfy to be calibrated (MAR-330).

The calibration asks the SAM for cells by label and takes a cell that is not there as
zero, so a SAM with other labels, or an empty one, calibrated to a model of zeros.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from equilibria.babel.har.checks import stop
from equilibria.babel.sam_checks import SAMKey, account, not_numbers, unbalanced

# What the calibration reads: labor, capital, agents, sectors, goods, exports, savings
# and stocks, and the margins of the Costa Rica SAM.
CATEGORIES = ("L", "K", "AG", "J", "I", "X", "OTH", "MARG")
REQUIRED = (("AG", "GVT"), ("AG", "ROW"), ("OTH", "INV"))
TAX_ACCOUNTS = ("TD", "TI", "TM", "TX")

# (row category, column category): flows that cannot be negative. Taxes, transfers,
# savings and changes in stocks can.
NOT_NEGATIVE = {
    ("L", "J"): "a wage bill",
    ("K", "J"): "a payment to capital",
    ("I", "J"): "an intermediate use",
    ("I", "AG"): "a final consumption",
    ("I", "I"): "a margin",
    ("I", "X"): "an export margin",
    ("J", "I"): "a domestic sale",
    ("J", "X"): "an export sale",
    ("X", "AG"): "an export",
}


def check_pep_sam(
    values: Mapping[SAMKey, float],
    path: Path,
    sets: Mapping[str, Sequence[str]] | None = None,
) -> None:
    """Raise one ``ValueError`` with everything wrong in the SAM (labels in capitals).
    ``sets`` are the model's, when they do not come from the SAM itself."""
    values = {k: v for k, v in values.items() if v != 0}
    if not values:
        stop(path, ["there is no SAM in it, or all its cells are zero"])
    accounts = sorted({k[:2] for k in values} | {k[2:] for k in values})
    problems = not_numbers(values) + _wrong_accounts(accounts, sets)
    problems += [
        f"{account(k[:2])} <- {account(k[2:])} is {what} and is negative: {v:,.6g}"
        for k, v in values.items()
        if v < 0 and (what := _what_cannot_be_negative(k))
    ]
    stop(path, problems)
    stop(path, unbalanced(values))


def _what_cannot_be_negative(key: SAMKey) -> str | None:
    if key[:2] == ("AG", "ROW") and key[2] == "I":
        return "an import"
    if key[0] == "I" and key[2:] == ("OTH", "INV"):
        return "an investment"
    return NOT_NEGATIVE.get((key[0], key[2]))


def _wrong_accounts(
    accounts: Sequence[tuple[str, str]], sets: Mapping[str, Sequence[str]] | None
) -> list[str]:
    problems = [f"no account {account(a)}" for a in REQUIRED if a not in accounts]
    found = {category for category, _ in accounts}
    names = {"L": "labor", "K": "capital", "J": "sector", "I": "good"}
    problems += [
        f"no {name} account (category {category})"
        for category, name in names.items()
        if category not in found
    ]
    strangers = sorted(found - set(CATEGORIES))
    if strangers:
        problems.append(
            f"the model does not read the categories {', '.join(strangers)}; it reads "
            f"{', '.join(CATEGORIES)}"
        )
    if sets is None:
        return problems
    members = {c: {e.upper() for e in sets[c]} for c in ("L", "K", "J", "I", "AG")}
    members["X"] = members["I"]
    # A tax on a factor is an agent account with the name of the factor.
    members["AG"] |= members["L"] | members["K"] | set(TAX_ACCOUNTS)
    unread = [account(a) for a in accounts if a[1] not in members.get(a[0], {a[1]})]
    if unread:
        problems.append(
            f"the model has no {', '.join(unread)}: its accounts are the ones of PEP "
            "V2.0. For a SAM with other sectors, goods or agents use "
            "PEPModelCalibratorDynamic or PEPModelCalibratorExcelDynamic, or pass sets"
        )
    return problems
