-- Two-press shared ink adjustment table.
-- A strip is globally unique by its physical id and keeps its owning press for
-- life; purpose, once confirmed, is immutable so fit-used strips can never
-- enter either press's blind pool.
CREATE TABLE ink_strips (
    id text PRIMARY KEY,
    press_code text NOT NULL CHECK (press_code IN ('press-a','press-b')),
    batch text NOT NULL,
    viscosity_s double precision NOT NULL CHECK (viscosity_s BETWEEN 10 AND 150),
    humidity_pct double precision NOT NULL CHECK (humidity_pct BETWEEN 0 AND 100),
    ink_temp_c double precision NOT NULL CHECK (ink_temp_c BETWEEN 5 AND 65),
    press_speed double precision NOT NULL CHECK (press_speed BETWEEN 0 AND 20000),
    return_flow_ml double precision NOT NULL CHECK (return_flow_ml BETWEEN 0 AND 2000),
    mix_minutes double precision NOT NULL CHECK (mix_minutes BETWEEN 0 AND 90),
    density double precision CHECK (density IS NULL OR density BETWEEN 0 AND 5),
    purpose text CHECK (purpose IS NULL OR purpose IN ('fit','blind')),
    claim_seq bigint,
    registered_at timestamptz NOT NULL DEFAULT now(),
    CHECK ((purpose IS NULL) = (claim_seq IS NULL))
);

-- Global confirmation order: the first transaction to confirm a purpose wins.
CREATE SEQUENCE ink_strips_claim_seq;

-- Drives both claim queries and per-press blind listing.
CREATE INDEX ink_strips_purpose ON ink_strips (press_code, purpose, id);
-- A late density lookup touches one physical strip.
CREATE INDEX ink_strips_open_density ON ink_strips (id) WHERE density IS NULL;
