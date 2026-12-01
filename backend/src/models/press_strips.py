"""PostgreSQL-backed strip registry.

Mirrors ``InMemoryStripRegistry``. Each claim runs in one transaction and takes
``FOR UPDATE`` row locks on the eligible, still-unclaimed strips, so a
concurrent fit-pick and blind-pick serialize on the same rows: whichever
transaction confirms first sets the immutable purpose and the loser simply
re-selects from what remains, returning ``waiting`` when nothing is left.
"""
from src.database import pool
from src.domain.press import (
    ClaimOutcome,
    ClaimResult,
    PRESSES,
    Purpose,
    RegisterResult,
    Strip,
    StripOwnershipConflict,
    require_press,
)


_FIELDS = ("id", "press_code", "batch", "viscosity_s", "humidity_pct", "ink_temp_c",
           "press_speed", "return_flow_ml", "mix_minutes", "density", "purpose", "claim_seq")


def _strip(row) -> Strip:
    return Strip(
        strip_id=row["id"], press_code=row["press_code"], batch=row["batch"],
        viscosity_s=float(row["viscosity_s"]), humidity_pct=float(row["humidity_pct"]),
        ink_temp_c=float(row["ink_temp_c"]), press_speed=float(row["press_speed"]),
        return_flow_ml=float(row["return_flow_ml"]), mix_minutes=float(row["mix_minutes"]),
        density=None if row["density"] is None else float(row["density"]),
        purpose=None if row["purpose"] is None else Purpose(row["purpose"]),
        claim_seq=row["claim_seq"],
    )


class PostgresStripRegistry:
    def register(self, strip: Strip) -> RegisterResult:
        require_press(strip.press_code)
        with pool.connection() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"strip:{strip.strip_id}",))
            existing = conn.execute("SELECT * FROM ink_strips WHERE id=%s FOR UPDATE",
                                    (strip.strip_id,)).fetchone()
            if existing is None:
                conn.execute(
                    """INSERT INTO ink_strips(id,press_code,batch,viscosity_s,humidity_pct,
                    ink_temp_c,press_speed,return_flow_ml,mix_minutes,density)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    (strip.strip_id, strip.press_code, strip.batch, strip.viscosity_s,
                     strip.humidity_pct, strip.ink_temp_c, strip.press_speed,
                     strip.return_flow_ml, strip.mix_minutes, strip.density),
                )
                return RegisterResult(strip=strip, inserted=True, backfilled=False)
            if existing["press_code"] != strip.press_code:
                raise StripOwnershipConflict(
                    f"Strip {strip.strip_id} already belongs to {existing['press_code']}; "
                    f"backfill from {strip.press_code} is rejected."
                )
            backfilled = False
            if existing["density"] is None and strip.density is not None:
                conn.execute("UPDATE ink_strips SET density=%s WHERE id=%s AND density IS NULL",
                             (strip.density, strip.strip_id))
                existing = conn.execute("SELECT * FROM ink_strips WHERE id=%s",
                                        (strip.strip_id,)).fetchone()
                backfilled = True
            return RegisterResult(strip=_strip(existing), inserted=False, backfilled=backfilled)

    def record_density(self, strip_id: str, density: float) -> Strip:
        with pool.connection() as conn:
            row = conn.execute(
                """UPDATE ink_strips SET density=COALESCE(density,%s)
                WHERE id=%s RETURNING *""", (density, strip_id),
            ).fetchone()
            if row is None:
                raise KeyError(strip_id)
            return _strip(row)

    def claim_fit(self, count: int) -> list[ClaimResult]:
        if count <= 0:
            raise ValueError("Fit claim count must be positive.")
        results: list[ClaimResult] = []
        with pool.connection() as conn:
            claimed = 0
            # Round-robin per press keeps both machines represented in the fit.
            while claimed < count:
                progressed = False
                for press in PRESSES:
                    if claimed >= count:
                        break
                    row = conn.execute(
                        """SELECT * FROM ink_strips WHERE press_code=%s AND purpose IS NULL
                        ORDER BY id FOR UPDATE SKIP LOCKED LIMIT 1""", (press,),
                    ).fetchone()
                    if row is not None:
                        results.append(ClaimResult(ClaimOutcome.CLAIMED, self._confirm(conn, row, Purpose.FIT)))
                        claimed += 1
                        progressed = True
                if not progressed:
                    break
            results.extend(ClaimResult(ClaimOutcome.WAITING, None, "no_eligible_fit_strip")
                           for _ in range(count - claimed))
        return results

    def claim_blind(self, press_code: str, count: int) -> list[ClaimResult]:
        require_press(press_code)
        if count <= 0:
            raise ValueError("Blind claim count must be positive.")
        results: list[ClaimResult] = []
        with pool.connection() as conn:
            rows = conn.execute(
                """SELECT * FROM ink_strips WHERE press_code=%s AND purpose IS NULL
                ORDER BY id FOR UPDATE SKIP LOCKED LIMIT %s""", (press_code, count),
            ).fetchall()
            for row in rows:
                results.append(ClaimResult(ClaimOutcome.CLAIMED, self._confirm(conn, row, Purpose.BLIND)))
            results.extend(ClaimResult(ClaimOutcome.WAITING, None, "no_eligible_blind_strip")
                           for _ in range(count - len(rows)))
        return results

    def _confirm(self, conn, row, purpose: Purpose) -> Strip:
        updated = conn.execute(
            """UPDATE ink_strips SET purpose=%s, claim_seq=nextval('ink_strips_claim_seq')
            WHERE id=%s AND purpose IS NULL RETURNING *""",
            (purpose.value, row["id"]),
        ).fetchone()
        if updated is None:  # another transaction won the race between select and update
            raise RuntimeError(f"Strip {row['id']} was claimed concurrently.")
        return _strip(updated)

    def get(self, strip_id: str) -> Strip | None:
        with pool.connection() as conn:
            row = conn.execute("SELECT * FROM ink_strips WHERE id=%s", (strip_id,)).fetchone()
        return None if row is None else _strip(row)

    def list_strips(self, press_code=None, purpose=None, complete_only=False) -> list[Strip]:
        clauses, args = [], []
        if press_code is not None:
            require_press(press_code)
            clauses.append("press_code=%s")
            args.append(press_code)
        if purpose is not None:
            clauses.append("purpose=%s")
            args.append(purpose.value)
        if complete_only:
            clauses.append("density IS NOT NULL")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with pool.connection() as conn:
            rows = conn.execute(
                f"SELECT {', '.join(_FIELDS)} FROM ink_strips {where} ORDER BY press_code,id",
                args,
            ).fetchall()
        return [_strip(row) for row in rows]

    def per_press_counts(self) -> dict:
        with pool.connection() as conn:
            rows = conn.execute(
                """SELECT press_code, purpose, count(*) AS total,
                count(*) FILTER (WHERE density IS NOT NULL) AS complete
                FROM ink_strips GROUP BY press_code, purpose"""
            ).fetchall()
        summary = {press: {"fit": 0, "blind": 0, "blind_complete": 0, "available": 0}
                   for press in PRESSES}
        for row in rows:
            bucket = summary[row["press_code"]]
            if row["purpose"] == Purpose.FIT.value:
                bucket["fit"] = row["total"]
            elif row["purpose"] == Purpose.BLIND.value:
                bucket["blind"] = row["total"]
                bucket["blind_complete"] = row["complete"]
            else:
                bucket["available"] = row["total"]
        return summary
