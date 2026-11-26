"""Conservative English financial quantity bindings, supplementary to model review.

Recognized metrics must match a value in the same local evidence clause. Unknown
metrics still require semantic review; these checks do not prove entailment.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal


METRICS = {
    "revenue_growth": r"(?:revenue|sales)\s+growth(?:\s+rate)?",
    "net_income": r"net\s+(?:income|profit|earnings)|净利润",
    "operating_income": r"operating\s+(?:income|profit)|营业利润",
    "gross_profit": r"gross\s+profit|毛利润",
    "gross_margin": r"gross\s+margin|毛利率",
    "operating_margin": r"operating\s+margin|营业利润率",
    "eps": r"(?:diluted\s+)?(?:earnings\s+per\s+share|eps)|每股收益",
    "free_cash_flow": r"free\s+cash\s+flow|自由现金流",
    "operating_cash_flow": r"(?:operating\s+cash\s+flow|cash\s+flow\s+from\s+operations)",
    "revenue": r"(?:total\s+)?(?:revenue|sales)|营收|营业收入",
}
METRIC = re.compile("|".join(f"(?<![A-Za-z])(?P<{key}>{value})(?![A-Za-z])"
                             for key, value in METRICS.items()), re.I)
NUMBER = re.compile(
    r"(?<![\w.])(?P<sign>[-+−])?(?P<currency>[$€£¥])?\s*"
    r"(?P<value>\d[\d,]*(?:\.\d+)?)(?:\s*(?P<unit>billion|million|thousand|percentage\s+points?|percent|%|bps|bn|mn))?",
    re.I,
)
PERIOD = re.compile(r"\b(?:Q[1-4]|FY\s*20\d{2}|fiscal\s+(?:year\s+)?20\d{2}|20\d{2}-\d{2}-\d{2})\b"
                    r"|(?<=Q[1-4] )20\d{2}\b|(?<=in )20\d{2}\b|(?<=for )20\d{2}\b", re.I)
SCALE = {"billion": Decimal(10**9), "bn": Decimal(10**9), "million": Decimal(10**6),
         "mn": Decimal(10**6), "thousand": Decimal(1000)}
CURRENCIES = {"USD": r"\$|\bUSD\b|\bU\.?S\.? dollars?\b", "EUR": r"€|\bEUR\b|\beuros?\b",
              "GBP": r"£|\bGBP\b", "CNY": r"\bCNY\b|\bRMB\b|\byuan\b", "JPY": r"\bJPY\b|\byen\b"}


@dataclass(frozen=True)
class Quantity:
    value: Decimal
    unit: str
    start: int
    end: int


def quantities(text):
    # Mask period identifiers without shifting offsets.
    masked = PERIOD.sub(lambda m: " " * len(m.group()), text)
    result = []
    for match in NUMBER.finditer(masked):
        value = Decimal(match["value"].replace(",", ""))
        if match["sign"] in {"-", "−"}:
            value = -value
        unit = (match["unit"] or "").lower()
        value *= SCALE.get(unit, Decimal(1))
        if unit in {"%", "percent", "bps"} or unit.startswith("percentage"):
            value /= Decimal(10000 if unit == "bps" else 100)
            kind = "points" if unit == "bps" or unit.startswith("percentage") else "ratio"
        else:
            kind = "amount"
        result.append(Quantity(value, kind, match.start(), match.end()))
    return result


def _direction(text):
    if re.search(r"\b(?:fell|declin\w*|decreas\w*|down|drop\w*)\b|下降|减少", text, re.I):
        return "down"
    if re.search(r"\b(?:rose|ris\w*|increas\w*|grew|growth|up)\b|增长|上升", text, re.I):
        return "up"
    return ""


def _negated(text):
    return bool(re.search(r"\b(?:not|never|no)\b|未|没有", text, re.I))


def bound_facts(text):
    """Bind each quantity to its nearest metric within a sentence/semicolon clause."""
    result = []
    # Do not split decimals or the abbreviation U.S.
    normalized = re.sub(r"U\.?S\.?\s+dollars?", "USD", text, flags=re.I)
    normalized = re.sub(r"\b(first|second|third|fourth)\s+(?:fiscal\s+)?quarter\b",
                        lambda m: "Q" + str(["first", "second", "third", "fourth"].index(m[1].lower()) + 1),
                        normalized, flags=re.I)
    for clause in re.split(r"(?<=[.!?])\s+(?=[A-Z])|[;；\n]|。", normalized):
        metrics = list(METRIC.finditer(clause))
        for quantity in quantities(clause):
            before = [m for m in metrics if m.end() <= quantity.start]
            after = [m for m in metrics if m.start() >= quantity.end]
            metric = before[-1] if before else (after[0] if after else None)
            if metric is None:
                continue
            following = next((m.start() for m in metrics if m.start() > metric.start()), len(clause))
            left = metric.start() if before else 0
            local = clause[left:following]
            periods = {}
            for p in PERIOD.finditer(clause[:quantity.start]):
                value = p.group().upper().replace(" ", "")
                category = "quarter" if value.startswith("Q") else "date" if "-" in value else "year"
                periods[category] = value.replace("FISCALYEAR", "FY").replace("FISCAL", "FY")
            if not periods:
                for p in PERIOD.finditer(clause[quantity.end:following]):
                    value = p.group().upper().replace(" ", "")
                    category = "quarter" if value.startswith("Q") else "date" if "-" in value else "year"
                    periods.setdefault(category, value)
            relation = list(re.finditer(r"\b(compared with|compared to|versus|vs|prior|previous|from|to)\b",
                                        clause[left:quantity.start], re.I))
            comparison = bool(relation and relation[-1].group().lower() != "to")
            following_values = [q.start for q in quantities(clause) if q.start > quantity.start]
            tail = clause[quantity.end:min(following_values, default=following)]
            if re.search(r"\b(?:prior|previous)\b", tail, re.I):
                comparison = True
            if re.search(r"\b(?:prior|previous)\s*$", clause[:left], re.I):
                comparison = True
            currencies = frozenset(k for k, p in CURRENCIES.items() if re.search(p, local, re.I))
            result.append((metric.lastgroup, quantity.value, quantity.unit, currencies,
                           frozenset(periods.items()), _direction(local),
                           _negated(local) or bool(re.search(r"\b(?:no|not)\s*$", clause[:left], re.I)), comparison))
    return result


def quantity_binding_error(claim, quotation):
    values = {(q.value, q.unit) for q in quantities(quotation)}
    if any((q.value, q.unit) not in values for q in quantities(claim)):
        return "A numerical amount or unit is missing from the exact quotation"
    evidence_facts = bound_facts(quotation)
    for metric, value, unit, currencies, periods, direction, negated, comparison in bound_facts(claim):
        matching = [f for f in evidence_facts if f[:3] == (metric, value, unit)
                    and currencies.issubset(f[3]) and periods.issubset(f[4])
                    and (not direction or f[5] == direction) and negated == f[6] and comparison == f[7]]
        if not matching:
            return "Metric, value, currency, period or direction is not bound together in the exact quotation"
    # Also block simple directional/negative reversals without numbers.
    if METRIC.search(claim) and not quantities(claim):
        if _direction(claim) and _direction(claim) != _direction(quotation):
            return "Financial direction differs from the exact quotation"
        if _negated(claim) != _negated(quotation):
            return "Negation differs from the exact quotation"
    return None
