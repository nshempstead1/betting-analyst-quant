from decimal import ROUND_CEILING, ROUND_HALF_EVEN
from decimal import Decimal as D

CENT = D(".01")


def money(v):
    return v.quantize(CENT, rounding=ROUND_HALF_EVEN)


def fee(q, p, kalshi=False):
    if kalshi:
        return (D(".07") * q * p * (1 - p)).quantize(CENT, rounding=ROUND_CEILING)
    return money(D(".0695") * q * p * (1 - p))


def buy(p, won, available=None, rebate=False, kalshi=False):
    p = D(str(p))
    if not 0 < p < 1:
        return None
    n = int(D(25) / p)
    if available is not None:
        n = min(n, int(D(str(available))))
    while n > 0 and n * p + fee(n, p, kalshi) > 25:
        n -= 1
    if not n:
        return None
    f = fee(n, p, kalshi)
    refund = money(f * D(".70")) if rebate else D(0)
    cost = n * p + f
    return {"quantity": n, "fee": f, "spent": cost, "net": n * int(won) - cost + refund}
