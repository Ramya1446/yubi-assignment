"""Independent high-precision reference pricer (``decimal``, 50 significant digits).

It consumes the same exact (Fraction) compiled cash flows as the float engine but
performs discounting in arbitrary precision, so tests can bound the float64
kernel's numerical error independently of the convention logic.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction

from .schedule import CompiledBond


def _dec(x: Fraction) -> Decimal:
    return Decimal(x.numerator) / Decimal(x.denominator)


def dirty_price(cb: CompiledBond, y: Fraction | str | float) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 50
        yd = Decimal(str(y)) if not isinstance(y, Fraction) else _dec(y)
        base = Decimal(1) + yd / Decimal(cb.comp_freq)
        total = Decimal(0)
        for f in cb.flows:  # same left-to-right order as the float kernel
            total += _dec(f.amount) * (base ** (-_dec(f.t_units)))
        return +total


def clean_price(cb: CompiledBond, y) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 50
        return dirty_price(cb, y) - _dec(cb.accrued)


def exact_dirty_price(cb: CompiledBond, y: Fraction | str) -> Fraction:
    """Exact rational price when every exponent is an integer (settlement on a
    coupon date, regular periods). Raises ValueError otherwise."""
    yq = Fraction(y)
    base = 1 + yq / cb.comp_freq
    total = Fraction(0)
    for f in cb.flows:
        if f.t_units.denominator != 1:
            raise ValueError("non-integer exponent: price is irrational, use dirty_price()")
        total += f.amount / base ** int(f.t_units)
    return total


def exact_clean_price(cb: CompiledBond, y: Fraction | str) -> Fraction:
    return exact_dirty_price(cb, y) - cb.accrued
