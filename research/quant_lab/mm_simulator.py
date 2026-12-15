"""Isolated Offline Event-Driven Market-Making Integrity Simulator (Quant Lab V2).

Resolves Audit Defects A1–A10 from `docs/QUANT_V2_DEVELOPMENT_PLAN.md` in an isolated,
strictly offline module (zero network calls, zero exchange SDK imports, zero mutation
of production `src/betting_analyst/pm_us_mm.py` or legacy shadow ledgers):

  - A1: Causal event ordering + explicit cancel-ack latency (`t_ack = t_req + latency_ms`);
        trades before `t_ack` fill the order; identical/missing timestamps flagged `AMBIGUOUS`.
  - A2: Trade-tape-only queue depletion with partial fills; cancel-only book drops NEVER
        invent fills (`UNVERIFIED_BOOK_DROP` / `UNVERIFIED_SNAPSHOT`).
  - A3: Official settlement only (`YES_WIN`, `NO_WIN`, `VOID_REFUND`, `CORRECTION`);
        near-99c / near-1c midpoints remain `OPEN_UNSETTLED` (mark-to-market only).
  - A4: Equal-contract paired accounting + exact `Decimal` cash/position conservation +
        separate residual unmatched inventory P&L under both terminal outcomes.
  - A5/A6: Hard fail-closed invalidation on stale reference feed, live/in-play status,
           unknown market status, or missing BBO (zero 36h hanging quotes).
  - A7: Sequence validation, duplicate/out-of-order rejection, reconnect gap fail-closed,
        and source-clock drift reporting.
  - A8: Immutable fixed-horizon markouts (`1s`, `10s`, `60s`, `300s`) stamped once from
        causal mid-price tape; unsampled horizons remain `None` (never overwritten or zeroed).
  - A9: Effective-dated fee schedule; unknown period sets `fee_status="UNKNOWN"` and
        `fee_usd=None` (never silently defaults to `$0.00`).
  - A10: Strict separation between evidence-based replay metrics and hypothetical/legacy
         counterfactual figures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Mapping, Sequence

D0 = Decimal("0")
D1 = Decimal("1")
Q4 = Decimal("0.0001")
Q2 = Decimal("0.01")

MARKOUT_HORIZONS_SEC: tuple[int, ...] = (1, 10, 60, 300)


def _dec(val: Decimal | float | int | str) -> Decimal:
    return val if isinstance(val, Decimal) else Decimal(str(val))


def _q4(val: Decimal) -> Decimal:
    return val.quantize(Q4, rounding=ROUND_HALF_UP)


def _require_utc(dt: datetime | None, label: str) -> datetime:
    if dt is None or not isinstance(dt, datetime) or dt.utcoffset() is None:
        raise ValueError(f"{label} must be a timezone-aware UTC datetime")
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class FeeScheduleEntry:
    """Effective-dated exchange fee rule (no silent zero-fee assumptions)."""

    venue: str
    role: str  # "MAKER" | "TAKER"
    effective_from_utc: datetime
    effective_to_utc: datetime | None  # None = open-ended verified schedule
    theta: Decimal  # e.g., Decimal("0") for verified $0 maker, Decimal("0.0695") for taker
    rebate_fraction: Decimal = D0  # e.g., Decimal("0.70") for dated EOY API taker rebate
    source_doc: str = ""

    def matches(self, venue: str, role: str, ts_utc: datetime) -> bool:
        if self.venue.lower() != venue.lower() or self.role.upper() != role.upper():
            return False
        t = _require_utc(ts_utc, "ts_utc")
        lo = _require_utc(self.effective_from_utc, "effective_from_utc")
        if t < lo:
            return False
        if self.effective_to_utc is not None:
            hi = _require_utc(self.effective_to_utc, "effective_to_utc")
            if t > hi:
                return False
        return True

    def compute_fee(self, price: Decimal, contracts: Decimal) -> Decimal:
        """Gross-minus-rebate fee = theta * p * (1 - p) * contracts * (1 - rebate)."""
        gross = self.theta * price * (D1 - price) * contracts
        net = gross * (D1 - self.rebate_fraction)
        return _q4(net)


class FeeSchedule:
    def __init__(self, entries: Sequence[FeeScheduleEntry] = ()) -> None:
        self.entries = tuple(entries)

    def resolve_fee(
        self,
        *,
        venue: str,
        role: str,
        ts_utc: datetime,
        price: Decimal,
        contracts: Decimal,
    ) -> tuple[Decimal | None, str]:
        """Return `(fee_usd, fee_status)`; returns `(None, 'UNKNOWN')` when undated."""
        for e in self.entries:
            if e.matches(venue, role, ts_utc):
                return e.compute_fee(price, contracts), "VERIFIED"
        return None, "UNKNOWN"


@dataclass(frozen=True)
class ReplayEvent:
    """Causal market / lifecycle event with receipt timestamp, optional source timestamp & sequence."""

    event_type: str  # BOOK_DELTA | TRADE | SNAPSHOT_ONLY | FEED_STATUS | RECONNECT_GAP | OFFICIAL_SETTLEMENT
    receipt_utc: datetime | None
    market_slug: str
    seq: int | None = None
    source_utc: datetime | None = None
    payload: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class SimOrder:
    order_id: str
    pair_id: str | None
    market_slug: str
    side: str  # "YES" | "NO"
    price: Decimal  # Paid price per contract for THIS side (0.01..0.99)
    initial_contracts: Decimal
    leaves_contracts: Decimal
    queue_ahead_contracts: Decimal
    posted_utc: datetime
    status: str = "OPEN"  # OPEN | PARTIALLY_FILLED | FILLED | CANCEL_PENDING | CANCELED | AMBIGUOUS
    cancel_requested_utc: datetime | None = None
    cancel_ack_utc: datetime | None = None
    cancel_reason: str | None = None
    filled_contracts: Decimal = D0


@dataclass
class FillRecord:
    fill_id: str
    order_id: str
    pair_id: str | None
    market_slug: str
    side: str
    price: Decimal
    contracts: Decimal
    fill_utc: datetime
    fill_evidence: str  # "TRADE_TAPE_VERIFIED"
    fee_usd: Decimal | None
    fee_status: str  # "VERIFIED" | "UNKNOWN"
    markouts_cents: dict[int, float | None] = field(default_factory=lambda: {h: None for h in MARKOUT_HORIZONS_SEC})
    markout_stamped_utc: dict[int, str | None] = field(default_factory=lambda: {h: None for h in MARKOUT_HORIZONS_SEC})


class IntegrityMMSimulator:
    """Deterministic, cash-conserving offline MM event replay engine."""

    def __init__(
        self,
        *,
        initial_cash_usd: Decimal | float | str = Decimal("1000.00"),
        venue: str = "polymarket_us",
        cancel_ack_latency_ms: int = 150,
        max_feed_age_sec: float = 180.0,
        fee_schedule: FeeSchedule | None = None,
    ) -> None:
        self.initial_cash_usd = _q4(_dec(initial_cash_usd))
        self.cash_usd = self.initial_cash_usd
        self.venue = venue
        self.cancel_ack_latency_ms = int(cancel_ack_latency_ms)
        self.max_feed_age_sec = float(max_feed_age_sec)
        self.fee_schedule = fee_schedule or FeeSchedule()

        self.orders: dict[str, SimOrder] = {}
        self.fills: list[FillRecord] = []
        self.yes_pos: dict[str, Decimal] = {}
        self.no_pos: dict[str, Decimal] = {}
        self.yes_cost: dict[str, Decimal] = {}
        self.no_cost: dict[str, Decimal] = {}

        self.latest_bbo: dict[str, tuple[Decimal, Decimal]] = {}
        self.last_seq: dict[str, int] = {}
        self.clock_drifts_ms: list[float] = []
        self.anomalies: list[dict[str, Any]] = []
        self.unverified_book_drops: int = 0
        self.unverified_snapshot_events: int = 0
        self.ambiguous_events: list[dict[str, Any]] = []
        self.settlements: dict[str, list[dict[str, Any]]] = {}
        self.realized_settlement_cash: dict[str, Decimal] = {}
        self.total_verified_fees_usd: Decimal = D0
        self.unknown_fee_fill_count: int = 0
        self.invalidated_markets: dict[str, str] = {}
        self._fill_seq = 0

    def post_equal_contract_pair(
        self,
        *,
        pair_id: str,
        market_slug: str,
        yes_price: Decimal | float | str,
        no_price: Decimal | float | str,
        contracts: Decimal | float | str,
        posted_utc: datetime,
        yes_queue_ahead: Decimal | float | str = D0,
        no_queue_ahead: Decimal | float | str = D0,
    ) -> tuple[SimOrder, SimOrder]:
        """A4: Post complementary YES/NO quotes with EQUAL contract quantities."""
        ts = _require_utc(posted_utc, "posted_utc")
        if market_slug in self.invalidated_markets:
            raise RuntimeError(f"Market {market_slug} is invalidated ({self.invalidated_markets[market_slug]})")
        qty = _q4(_dec(contracts))
        yp = _q4(_dec(yes_price))
        np = _q4(_dec(no_price))
        if qty <= D0 or not (Decimal("0.01") <= yp <= Decimal("0.99")) or not (Decimal("0.01") <= np <= Decimal("0.99")):
            raise ValueError("Invalid equal-contract pair prices or quantity")

        o_yes = SimOrder(
            order_id=f"{pair_id}_yes",
            pair_id=pair_id,
            market_slug=market_slug,
            side="YES",
            price=yp,
            initial_contracts=qty,
            leaves_contracts=qty,
            queue_ahead_contracts=_q4(_dec(yes_queue_ahead)),
            posted_utc=ts,
        )
        o_no = SimOrder(
            order_id=f"{pair_id}_no",
            pair_id=pair_id,
            market_slug=market_slug,
            side="NO",
            price=np,
            initial_contracts=qty,
            leaves_contracts=qty,
            queue_ahead_contracts=_q4(_dec(no_queue_ahead)),
            posted_utc=ts,
        )
        self.orders[o_yes.order_id] = o_yes
        self.orders[o_no.order_id] = o_no
        return o_yes, o_no

    def post_order(
        self,
        *,
        order_id: str,
        market_slug: str,
        side: str,
        price: Decimal | float | str,
        contracts: Decimal | float | str,
        posted_utc: datetime,
        queue_ahead: Decimal | float | str = D0,
        pair_id: str | None = None,
    ) -> SimOrder:
        ts = _require_utc(posted_utc, "posted_utc")
        if market_slug in self.invalidated_markets:
            raise RuntimeError(f"Market {market_slug} is invalidated ({self.invalidated_markets[market_slug]})")
        sd = str(side).upper().strip()
        if sd not in {"YES", "NO"}:
            raise ValueError(f"Invalid side '{side}'")
        o = SimOrder(
            order_id=order_id,
            pair_id=pair_id,
            market_slug=market_slug,
            side=sd,
            price=_q4(_dec(price)),
            initial_contracts=_q4(_dec(contracts)),
            leaves_contracts=_q4(_dec(contracts)),
            queue_ahead_contracts=_q4(_dec(queue_ahead)),
            posted_utc=ts,
        )
        self.orders[order_id] = o
        return o

    def request_cancel(self, order_id: str, req_utc: datetime, reason: str) -> None:
        """A1: Schedule cancel effective strictly at `req_utc + cancel_ack_latency_ms`."""
        ts = _require_utc(req_utc, "req_utc")
        o = self.orders.get(order_id)
        if not o or o.status not in {"OPEN", "PARTIALLY_FILLED"}:
            return
        o.status = "CANCEL_PENDING"
        o.cancel_requested_utc = ts
        o.cancel_ack_utc = ts + timedelta(milliseconds=self.cancel_ack_latency_ms)
        o.cancel_reason = reason

    def _invalidate_market_fail_closed(self, market_slug: str, ts_utc: datetime, reason: str) -> None:
        """A5/A6/A7: Hard fail-closed invalidation (cancels all resting orders with latency model)."""
        self.invalidated_markets[market_slug] = reason
        self.anomalies.append({"type": "MARKET_INVALIDATED", "market_slug": market_slug, "utc": ts_utc.isoformat(), "reason": reason})
        for o in self.orders.values():
            if o.market_slug == market_slug and o.status in {"OPEN", "PARTIALLY_FILLED"}:
                self.request_cancel(o.order_id, ts_utc, reason=f"FAIL_CLOSED:{reason}")

    def _finalize_due_cancels(self, current_utc: datetime, market_slug: str) -> None:
        """Finalize any CANCEL_PENDING order whose `cancel_ack_utc < current_utc`."""
        for o in self.orders.values():
            if o.market_slug != market_slug or o.status != "CANCEL_PENDING" or o.cancel_ack_utc is None:
                continue
            if o.cancel_ack_utc < current_utc:
                o.status = "CANCELED"
                o.leaves_contracts = D0

    def _stamp_markouts(self, market_slug: str, now_utc: datetime, yes_bid: Decimal, yes_ask: Decimal) -> None:
        """A8: Stamp immutable fixed-horizon markouts ONCE when horizon elapses."""
        yes_mid = (yes_bid + yes_ask) / Decimal("2")
        for f in self.fills:
            if f.market_slug != market_slug:
                continue
            elapsed_s = (now_utc - f.fill_utc).total_seconds()
            side_mid = yes_mid if f.side == "YES" else (D1 - yes_mid)
            mk_cents = round(float((side_mid - f.price) * Decimal("100")), 4)
            for h in MARKOUT_HORIZONS_SEC:
                if f.markouts_cents[h] is None and elapsed_s >= float(h):
                    f.markouts_cents[h] = mk_cents
                    f.markout_stamped_utc[h] = now_utc.isoformat()

    def process_event(self, ev: ReplayEvent) -> None:
        """Process a single causal replay event strictly in receipt order."""
        # A1/A7: Missing receipt timestamp -> reject & record ambiguity
        if ev.receipt_utc is None or ev.receipt_utc.utcoffset() is None:
            self.ambiguous_events.append(
                {"type": "MISSING_TIMESTAMP", "event_type": ev.event_type, "market_slug": ev.market_slug}
            )
            return
        now = ev.receipt_utc.astimezone(timezone.utc)
        slug = ev.market_slug

        # Source-clock drift tracking
        if ev.source_utc is not None and ev.source_utc.utcoffset() is not None:
            drift_ms = (now - ev.source_utc.astimezone(timezone.utc)).total_seconds() * 1000.0
            self.clock_drifts_ms.append(round(drift_ms, 2))

        # A7: Sequence validation (duplicate / out-of-order rejection & gap fail-closed)
        if ev.seq is not None:
            prev_seq = self.last_seq.get(slug)
            if prev_seq is not None:
                if ev.seq <= prev_seq:
                    self.anomalies.append(
                        {"type": "DUPLICATE_OR_OOO_SEQ", "market_slug": slug, "seq": ev.seq, "prev_seq": prev_seq}
                    )
                    return
                if ev.seq > prev_seq + 1:
                    self._invalidate_market_fail_closed(slug, now, f"SEQUENCE_GAP ({prev_seq}->{ev.seq})")
            self.last_seq[slug] = ev.seq

        # Finalize cancels strictly acknowledged BEFORE this event timestamp
        self._finalize_due_cancels(now, slug)

        etype = ev.event_type.upper()
        p = ev.payload

        if etype == "RECONNECT_GAP":
            self._invalidate_market_fail_closed(slug, now, "RECONNECT_GAP")
            return

        if etype == "SNAPSHOT_ONLY":
            # A2: Snapshots alone NEVER prove fills!
            self.unverified_snapshot_events += 1
            return

        if etype == "FEED_STATUS":
            # A5/A6: Hard fail-closed on live in-play, unknown status, stale feed, or missing BBO
            is_live = bool(p.get("is_live", False))
            mins_to_start = p.get("minutes_to_start")
            mkt_status = str(p.get("market_status") or "OPEN").upper()
            feed_age_sec = p.get("feed_age_sec")
            missing_bbo = bool(p.get("missing_bbo", False))
            if is_live or (mins_to_start is not None and float(mins_to_start) <= 0.0):
                self._invalidate_market_fail_closed(slug, now, "LIVE_IN_PLAY")
            elif mkt_status not in {"OPEN", "PREGAME"}:
                self._invalidate_market_fail_closed(slug, now, f"MARKET_STATUS_{mkt_status}")
            elif feed_age_sec is not None and float(feed_age_sec) > self.max_feed_age_sec:
                self._invalidate_market_fail_closed(slug, now, f"STALE_FEED ({feed_age_sec:.0f}s)")
            elif missing_bbo:
                self._invalidate_market_fail_closed(slug, now, "MISSING_BBO")
            return

        if etype == "BOOK_DELTA":
            # A2 & A3: Update BBO & stamp immutable markouts, NEVER invent fills or >=0.99 settlement!
            yb_raw = p.get("yes_bid")
            ya_raw = p.get("yes_ask")
            if yb_raw is None or ya_raw is None:
                self._invalidate_market_fail_closed(slug, now, "MISSING_BBO_IN_DELTA")
                return
            yb = _q4(_dec(yb_raw))
            ya = _q4(_dec(ya_raw))
            if not (D0 < yb < ya < D1):
                self._invalidate_market_fail_closed(slug, now, f"BROKEN_BBO ({yb}/{ya})")
                return
            prev_bbo = self.latest_bbo.get(slug)
            self.latest_bbo[slug] = (yb, ya)
            # Detect cancel-only book drop past any resting order (NOT a fill!)
            if prev_bbo is not None:
                for o in self.orders.values():
                    if o.market_slug != slug or o.status not in {"OPEN", "PARTIALLY_FILLED"}:
                        continue
                    side_bid = yb if o.side == "YES" else (D1 - ya)
                    if side_bid < o.price:
                        self.unverified_book_drops += 1
            self._stamp_markouts(slug, now, yb, ya)
            return

        if etype == "TRADE":
            # A1 & A2: Causal trade-tape fill with queue depletion & partial fills
            trade_yes_px = _q4(_dec(p["yes_price"]))
            trade_qty = _q4(_dec(p["contracts"]))
            if trade_qty <= D0:
                return
            for o in self.orders.values():
                if o.market_slug != slug or o.leaves_contracts <= D0:
                    continue
                if o.status not in {"OPEN", "PARTIALLY_FILLED", "CANCEL_PENDING"}:
                    continue

                # Check if trade hits or crosses our resting bid
                side_trade_px = trade_yes_px if o.side == "YES" else (D1 - trade_yes_px)
                if side_trade_px > o.price:
                    continue  # Trade did not reach our bid level

                # A1: Exact timestamp tie with cancel_ack -> AMBIGUOUS (never credit avoided loss!)
                if o.status == "CANCEL_PENDING" and o.cancel_ack_utc is not None:
                    if now == o.cancel_ack_utc:
                        o.status = "AMBIGUOUS"
                        self.ambiguous_events.append(
                            {
                                "type": "CANCEL_FILL_TIE",
                                "order_id": o.order_id,
                                "market_slug": slug,
                                "utc": now.isoformat(),
                            }
                        )
                        continue
                    if now > o.cancel_ack_utc:
                        o.status = "CANCELED"
                        o.leaves_contracts = D0
                        continue
                    # else now < o.cancel_ack_utc -> fill-before-cancel! Proceeds to fill!

                # A2: Queue-ahead depletion + partial fill support
                rem_vol = trade_qty
                if side_trade_px == o.price:
                    # Must deplete queue ahead at our price level first
                    if o.queue_ahead_contracts >= rem_vol:
                        o.queue_ahead_contracts = _q4(o.queue_ahead_contracts - rem_vol)
                        continue
                    rem_vol = _q4(rem_vol - o.queue_ahead_contracts)
                    o.queue_ahead_contracts = D0
                else:
                    # Trade printed strictly THROUGH our price level -> queue ahead cleared
                    o.queue_ahead_contracts = D0

                fill_qty = min(o.leaves_contracts, rem_vol)
                if fill_qty <= D0:
                    continue

                o.filled_contracts = _q4(o.filled_contracts + fill_qty)
                o.leaves_contracts = _q4(o.leaves_contracts - fill_qty)
                if o.leaves_contracts == D0:
                    o.status = "FILLED"
                elif o.status != "CANCEL_PENDING":
                    o.status = "PARTIALLY_FILLED"

                # Cash & position accounting (exact Decimal conservation)
                notional = _q4(fill_qty * o.price)
                fee_usd, fee_status = self.fee_schedule.resolve_fee(
                    venue=self.venue, role="MAKER", ts_utc=now, price=o.price, contracts=fill_qty
                )
                self.cash_usd = _q4(self.cash_usd - notional)
                if fee_usd is not None:
                    self.cash_usd = _q4(self.cash_usd - fee_usd)
                    self.total_verified_fees_usd = _q4(self.total_verified_fees_usd + fee_usd)
                else:
                    self.unknown_fee_fill_count += 1

                if o.side == "YES":
                    self.yes_pos[slug] = _q4(self.yes_pos.get(slug, D0) + fill_qty)
                    self.yes_cost[slug] = _q4(self.yes_cost.get(slug, D0) + notional)
                else:
                    self.no_pos[slug] = _q4(self.no_pos.get(slug, D0) + fill_qty)
                    self.no_cost[slug] = _q4(self.no_cost.get(slug, D0) + notional)

                self._fill_seq += 1
                self.fills.append(
                    FillRecord(
                        fill_id=f"fill_{self._fill_seq:05d}",
                        order_id=o.order_id,
                        pair_id=o.pair_id,
                        market_slug=slug,
                        side=o.side,
                        price=o.price,
                        contracts=fill_qty,
                        fill_utc=now,
                        fill_evidence="TRADE_TAPE_VERIFIED",
                        fee_usd=fee_usd,
                        fee_status=fee_status,
                    )
                )
            return

        if etype == "OFFICIAL_SETTLEMENT":
            # A3: Official settlement, VOID_REFUND, and CORRECTION (reverses prior payout cleanly!)
            outcome = str(p.get("outcome") or "").upper()
            if outcome not in {"YES_WIN", "NO_WIN", "VOID_REFUND"}:
                raise ValueError(f"Unsupported official settlement outcome '{outcome}'")
            is_correction = bool(p.get("is_correction", False))

            # Reverse previous settlement cash if this is an official correction
            prev_payout = self.realized_settlement_cash.get(slug, D0)
            if prev_payout != D0:
                if not is_correction:
                    self.anomalies.append({"type": "DUPLICATE_SETTLEMENT_IGNORED", "market_slug": slug})
                    return
                self.cash_usd = _q4(self.cash_usd - prev_payout)

            yq = self.yes_pos.get(slug, D0)
            nq = self.no_pos.get(slug, D0)
            yc = self.yes_cost.get(slug, D0)
            nc = self.no_cost.get(slug, D0)

            if outcome == "YES_WIN":
                payout = _q4(yq * D1)
            elif outcome == "NO_WIN":
                payout = _q4(nq * D1)
            else:  # VOID_REFUND returns exact entry principal
                payout = _q4(yc + nc)

            self.cash_usd = _q4(self.cash_usd + payout)
            self.realized_settlement_cash[slug] = payout
            self.settlements.setdefault(slug, []).append(
                {
                    "utc": now.isoformat(),
                    "outcome": outcome,
                    "is_correction": is_correction,
                    "payout_usd": str(payout),
                }
            )
            # Cancel any remaining resting orders on settled market
            for o in self.orders.values():
                if o.market_slug == slug and o.status in {"OPEN", "PARTIALLY_FILLED", "CANCEL_PENDING"}:
                    o.status = "CANCELED"
                    o.leaves_contracts = D0
                    o.cancel_reason = f"OFFICIAL_SETTLEMENT:{outcome}"
            return

    def replay(self, events: Sequence[ReplayEvent]) -> dict[str, Any]:
        for ev in events:
            self.process_event(ev)
        return self.reconcile_report()

    def reconcile_report(self) -> dict[str, Any]:
        """A4 & A10: Reconcile paired gross vs residual inventory under BOTH terminal outcomes & cash conservation."""
        all_slugs = sorted(set(self.yes_pos.keys()) | set(self.no_pos.keys()) | set(self.settlements.keys()))
        markets_report: dict[str, dict[str, Any]] = {}

        total_cost_spent = D0
        total_settled_payout = D0

        for slug in all_slugs:
            yq = self.yes_pos.get(slug, D0)
            nq = self.no_pos.get(slug, D0)
            yc = self.yes_cost.get(slug, D0)
            nc = self.no_cost.get(slug, D0)
            total_cost_spent = _q4(total_cost_spent + yc + nc)
            settled_payout = self.realized_settlement_cash.get(slug, D0)
            total_settled_payout = _q4(total_settled_payout + settled_payout)

            paired_qty = min(yq, nq)
            avg_y = _q4(yc / yq) if yq > D0 else D0
            avg_n = _q4(nc / nq) if nq > D0 else D0
            paired_cost = _q4(paired_qty * (avg_y + avg_n))
            paired_locked_gross_pnl = _q4(paired_qty * D1 - paired_cost)

            res_yes_qty = _q4(yq - paired_qty)
            res_no_qty = _q4(nq - paired_qty)
            res_cost = _q4((yc + nc) - paired_cost)

            # Exact terminal net P&L (before fees) under BOTH outcomes!
            # Total payout if YES wins = yq * $1; if NO wins = nq * $1
            pnl_if_yes_wins = _q4(yq * D1 - (yc + nc))
            pnl_if_no_wins = _q4(nq * D1 - (yc + nc))

            is_settled = slug in self.settlements and len(self.settlements[slug]) > 0
            latest_settlement = self.settlements[slug][-1] if is_settled else None
            bbo = self.latest_bbo.get(slug)
            mtm_val: Decimal | None = None
            if not is_settled and bbo is not None:
                ymid = (bbo[0] + bbo[1]) / Decimal("2")
                mtm_val = _q4(yq * ymid + nq * (D1 - ymid) - (yc + nc))

            markets_report[slug] = {
                "status": f"SETTLED:{latest_settlement['outcome']}" if is_settled else "OPEN_UNSETTLED",
                "yes_contracts": str(yq),
                "no_contracts": str(nq),
                "total_cost_usd": str(_q4(yc + nc)),
                "paired_contracts": str(paired_qty),
                "paired_locked_gross_pnl_usd": str(paired_locked_gross_pnl),
                "residual_yes_contracts": str(res_yes_qty),
                "residual_no_contracts": str(res_no_qty),
                "residual_cost_usd": str(res_cost),
                "scenario_gross_pnl_if_yes_wins_usd": str(pnl_if_yes_wins),
                "scenario_gross_pnl_if_no_wins_usd": str(pnl_if_no_wins),
                "realized_settlement_payout_usd": str(settled_payout) if is_settled else None,
                "mark_to_market_unrealized_pnl_usd": str(mtm_val) if mtm_val is not None else None,
            }

        # Exact cash conservation invariant:
        # cash_usd == initial_cash_usd - total_cost_spent - total_verified_fees_usd + total_settled_payout
        expected_cash = _q4(self.initial_cash_usd - total_cost_spent - self.total_verified_fees_usd + total_settled_payout)
        cash_conservation_error = _q4(self.cash_usd - expected_cash)

        # Immutable fixed-horizon markout summary (None if unsampled — NEVER 0.0!)
        horizon_summary: dict[str, dict[str, Any]] = {}
        for h in MARKOUT_HORIZONS_SEC:
            vals = [f.markouts_cents[h] for f in self.fills if f.markouts_cents[h] is not None]
            horizon_summary[f"{h}s"] = {
                "mean_cents": round(sum(vals) / len(vals), 4) if vals else None,
                "sampled_fills": len(vals),
                "missing_fills": len(self.fills) - len(vals),
            }

        return {
            "report_type": "EVIDENCE_BASED_REPLAY",
            "counterfactual_included": False,
            "initial_cash_usd": str(self.initial_cash_usd),
            "ending_cash_usd": str(self.cash_usd),
            "total_cost_spent_usd": str(total_cost_spent),
            "total_settled_payout_usd": str(total_settled_payout),
            "total_verified_fees_usd": str(self.total_verified_fees_usd),
            "unknown_fee_fill_count": self.unknown_fee_fill_count,
            "cash_conservation_error_usd": str(cash_conservation_error),
            "cash_conserved": cash_conservation_error == D0,
            "confirmed_fill_count": len(self.fills),
            "unverified_book_drops": self.unverified_book_drops,
            "unverified_snapshot_events": self.unverified_snapshot_events,
            "ambiguous_event_count": len(self.ambiguous_events),
            "invalidated_markets": dict(self.invalidated_markets),
            "immutable_markouts": horizon_summary,
            "clock_drift_ms_max": max(self.clock_drifts_ms) if self.clock_drifts_ms else None,
            "markets": markets_report,
            "anomalies": list(self.anomalies),
        }
