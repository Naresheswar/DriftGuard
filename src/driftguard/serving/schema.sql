-- Several service processes start together, so only one may create tables at a time.
SELECT pg_advisory_xact_lock(3, 0);

-- Safe to run repeatedly.

-- Customer history up to the start of the stream. Later history comes from `transactions`.
CREATE TABLE IF NOT EXISTS customer_snapshots (
    customer_id integer PRIMARY KEY,
    state       text NOT NULL
);

CREATE TABLE IF NOT EXISTS transactions (
    transaction_id bigint PRIMARY KEY,
    sequence       bigint GENERATED ALWAYS AS IDENTITY, -- order in which we scored them
    customer_id    integer NOT NULL,
    card_id        text NOT NULL,
    event_time     timestamp NOT NULL,
    amount         double precision NOT NULL,
    merchant_id    bigint NOT NULL,
    mcc            integer NOT NULL,
    city           text NOT NULL,
    state          text,
    channel        text NOT NULL,
    received_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS transactions_by_customer ON transactions (customer_id, sequence);

CREATE TABLE IF NOT EXISTS predictions (
    transaction_id bigint NOT NULL REFERENCES transactions,
    model_version  text NOT NULL,
    role           text NOT NULL CHECK (role IN ('current', 'silent')),
    score          double precision NOT NULL,
    threshold      double precision NOT NULL,
    decision       text NOT NULL CHECK (decision IN ('flag', 'allow')),
    reasons        jsonb NOT NULL,
    features       jsonb NOT NULL,
    latency_ms     double precision NOT NULL,
    scored_at      timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (transaction_id, model_version, role)
);
-- One live decision per transaction, even if the model changes between two retries.
CREATE UNIQUE INDEX IF NOT EXISTS one_current_prediction
    ON predictions (transaction_id) WHERE role = 'current';

-- Simulated "now": everything before this moment has been replayed.
CREATE TABLE IF NOT EXISTS stream_clock (
    only_row boolean PRIMARY KEY DEFAULT true CHECK (only_row),
    now      timestamp NOT NULL
);

-- True results, copied in only once their delay has passed.
CREATE TABLE IF NOT EXISTS labels (
    transaction_id bigint PRIMARY KEY REFERENCES transactions,
    is_fraud       boolean NOT NULL,
    event_time     timestamp NOT NULL,
    available_at   timestamp NOT NULL
);

-- 'bank' is the true result. 'analyst' is a person's decision, used until the bank's arrives.
ALTER TABLE labels ADD COLUMN IF NOT EXISTS source text NOT NULL DEFAULT 'bank'
    CHECK (source IN ('bank', 'analyst'));

-- Decisions from the review page. Kept after the true result arrives, to see how often they agree.
CREATE TABLE IF NOT EXISTS reviews (
    transaction_id bigint PRIMARY KEY REFERENCES transactions,
    is_fraud       boolean NOT NULL,
    reviewed_at    timestamptz NOT NULL DEFAULT now()
);

-- What each model version looked like on the period used to judge it.
CREATE TABLE IF NOT EXISTS reference_profiles (
    model_version text PRIMARY KEY,
    profile       jsonb NOT NULL
);

CREATE TABLE IF NOT EXISTS drift_reports (
    window_start  timestamp NOT NULL,
    window_end    timestamp NOT NULL,
    model_version text NOT NULL,
    feature       text NOT NULL,
    row_count     integer NOT NULL,
    psi           double precision, -- null when there were too few rows
    status        text NOT NULL,
    PRIMARY KEY (window_start, model_version, feature)
);

CREATE TABLE IF NOT EXISTS performance_reports (
    window_start           timestamp NOT NULL,
    window_end             timestamp NOT NULL,
    model_version          text NOT NULL,
    row_count              integer NOT NULL,
    frauds                 integer NOT NULL,
    alerts                 integer NOT NULL,
    frauds_caught          integer NOT NULL,
    total_cost             double precision NOT NULL,
    cost_if_never_alerting double precision NOT NULL,
    pr_auc                 double precision, -- null when there were too few frauds
    recall_at_max_fpr      double precision,
    predicted_to_actual    double precision,
    status                 text NOT NULL,
    PRIMARY KEY (window_start, model_version)
);

-- Every model change. The last row is the current state.
CREATE TABLE IF NOT EXISTS deployments (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    event       text NOT NULL
        CHECK (event IN ('initial', 'testing', 'promoted', 'rejected', 'rolled back')),
    champion    text NOT NULL,
    previous    text,
    challenger  text,
    test_start  timestamp,
    stream_time timestamp, -- simulated time of the change
    details     jsonb NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    CHECK ((challenger IS NULL) = (test_start IS NULL))
);

-- Which model each service process is using right now. A rollback waits for all of them.
CREATE TABLE IF NOT EXISTS service_workers (
    worker        text PRIMARY KEY,
    deployment_id bigint NOT NULL,
    seen_at       timestamptz NOT NULL DEFAULT now()
);

-- Dashboards are open to viewers without a login, so they may only read.
DO $$ BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'grafana_reader') THEN
        CREATE ROLE grafana_reader LOGIN PASSWORD 'grafana_reader';
    END IF;
END $$;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO grafana_reader;
