# Meta-learning experiment: each ERCOT load zone is a task.
#
# Question: a model has to start predicting spikes in a zone it has never been trained on, with only that zone's most
# recent ADAPT_DAYS days of data (30 by default, the "new market after 30 days" setting). Does a model that learned,
# across the other zones, how to adapt quickly (Reptile) beat the same net trained normally on the other zones and
# then fine-tuned on those same days?
#
#   Held-out zone  Houston, North, South and West, one at a time. Austin (AEN), San Antonio (CPS), LCRA and Rayburn
#                  (RAYBN) are only ever training zones.
#   Training data  every other zone's 2019 to 2023 hours (the usual training years)
#   Adapt window   the held-out zone's last ADAPT_DAYS days of 2023
#   Scored hours   all of the held-out zone's test hours (2024 on)
#
# Models, all scored on the same hours of the held-out zone:
#   meta_net_adapted        small net trained with Reptile across the other zones, then K steps on the adapt window
#   meta_net_no_adapt       that Reptile starting point with no adaptation
#   plain_net_tuned         the same net trained the usual way on the other zones, then fine-tuned on the window
#   plain_net_no_adapt      that plain net with no fine-tuning
#   forest_other_zones      the usual random forest trained on the other zones (never sees the held-out zone)
#   forest_window_only      the same forest trained on the adapt window alone
#   forest_own_history      reference: the forest trained on the held-out zone's own 2019 to 2023 (how the Houston
#                           model works now), i.e. what five years of local data buy
#   persistence             last hour's price, as in train_models.py
#
# Features: the same 19 (20 with gas for scarcity) as build_model_table.py, built from each zone's own price and its
# load. Zone load comes from ERCOT's weather zones (approximate match):
#   Houston = COAST, North = NORTH + NCENT + EAST, South = SOUTH + SCENT, West = WEST + FWEST,
#   Austin, San Antonio and LCRA = SCENT, Rayburn = NCENT.
# Wind and solar are statewide (EIA), so every zone shares them, as does the gas price. Load and net load are divided by
# the zone's mean load (over 2019-2023 for training zones, over the adapt window for the held-out zone) so zones of
# very different size are comparable. For Houston the script first rebuilds the usual model table and checks it
# matches build_model_table.py's (when that file is present).
#
# Data: data/processed/zones_hourly.csv.gz (from build_zone_hourly.py) and data/processed/houston_hourly_full.csv (for
# wind and solar), plus data/processed/henry_hub_daily.csv for scarcity runs.
#
#   python meta_zones.py [100 | scarcity | scarcity_nofloor] [adapt days, default 30]
#
# Outputs go to <run folder>/meta_zones/adapt_<N>d/.

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from multiprocessing import get_context
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from run_config import parse_run, scarcity_line, SCARCITY, HEAT_RATE, GAS_FILE

CFG = parse_run()
RUN = CFG["run"]
ADAPT_DAYS = int(sys.argv[2]) if len(sys.argv) > 2 else 30
OUT = f"{RUN}/meta_zones/adapt_{ADAPT_DAYS}d"
ZONES_FILE = "data/processed/zones_hourly.csv.gz"
HOURLY = "data/processed/houston_hourly_full.csv"

START = "2019-01-01"
TRAIN_END = pd.Timestamp("2023-12-31")
TUNE_END = pd.Timestamp("2022-12-31")         # settings are picked on 2023 with North held out
TUNE_ZONE = "NORTH"
HELD_OUT = ["HOUSTON", "NORTH", "SOUTH", "WEST"]
ZONE_LOAD = {"HOUSTON": ["COAST"], "NORTH": ["NORTH", "NCENT", "EAST"], "SOUTH": ["SOUTH", "SCENT"],
             "WEST": ["WEST", "FWEST"], "AEN": ["SCENT"], "CPS": ["SCENT"], "LCRA": ["SCENT"], "RAYBN": ["NCENT"]}
LOAD_FEATURES = ["load_lag1", "load_lag24", "net_load_lag1", "net_load_lag24"]

SEEDS = [0, 1, 2, 3, 4]
WORKERS = 2
HIDDEN = 64
META_ITERS = 3000
META_BATCH = 5
META_STEP = 0.5
PLAIN_LR = 1e-3
PLAIN_BATCH = 256
INNER_LRS = [0.003, 0.01, 0.03]
INNER_STEPS = [5, 20]
PLAIN_EPOCHS = [1, 3, 10]
BOOT = 1000

torch.set_num_threads(1)


# ---- 1. One model table per zone, same recipe as build_model_table.py ------------------------------------------------
def zone_hourly():
    z = pd.read_csv(ZONES_FILE, parse_dates=["timestamp"])
    # houston_hourly_full.csv labels each hour one hour earlier than ERCOT's hour-ending files and has no repeated fall
    # hour; put the zone file on the same clock so every zone lines up with the existing Houston data exactly.
    z = z[~z["second_pass"]].drop(columns="second_pass")
    z["timestamp"] = z["timestamp"] - pd.Timedelta(hours=1)
    ws = pd.read_csv(HOURLY, parse_dates=["timestamp"])
    ws = ws[~ws["second_pass"]][["timestamp", "wind_mw", "solar_mw"]]
    z = z.merge(ws, on="timestamp", how="inner")
    return z[z["timestamp"] >= START].set_index("timestamp").sort_index()


def zone_table(z, zone, gas):
    df = pd.DataFrame(index=z.index)
    df["price"] = z[f"price_LZ_{zone}"]
    df["load"] = z[[f"load_{w}" for w in ZONE_LOAD[zone]]].sum(axis=1)
    df["wind_mw"], df["solar_mw"] = z["wind_mw"], z["solar_mw"]
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h"))
    df["net_load"] = df["load"] - df["wind_mw"] - df["solar_mw"]

    feat = pd.DataFrame(index=df.index)
    for lag in [1, 2, 3, 24, 168]:
        feat[f"price_lag{lag}"] = df["price"].shift(lag)
    feat["price_mean_24h"] = df["price"].shift(1).rolling(24).mean()
    feat["price_max_24h"] = df["price"].shift(1).rolling(24).max()
    for lag in [1, 24]:
        feat[f"load_lag{lag}"] = df["load"].shift(lag)
        feat[f"net_load_lag{lag}"] = df["net_load"].shift(lag)
    feat["wind_lag1"] = df["wind_mw"].shift(1)
    feat["solar_lag1"] = df["solar_mw"].shift(1)
    t = feat.index
    feat["hour_sin"] = np.sin(2 * np.pi * t.hour / 24)
    feat["hour_cos"] = np.cos(2 * np.pi * t.hour / 24)
    feat["day_of_week"] = t.dayofweek
    feat["is_weekend"] = (t.dayofweek >= 5).astype(int)
    feat["month_sin"] = np.sin(2 * np.pi * t.month / 12)
    feat["month_cos"] = np.cos(2 * np.pi * t.month / 12)
    if CFG["label"] == SCARCITY:
        op_day = pd.DataFrame({"op_day": (feat.index - pd.Timedelta(hours=1)).normalize()}, index=feat.index)
        op_day.index.name = "timestamp"
        matched = pd.merge_asof(op_day.reset_index(), gas, left_on="op_day", right_on="date",
                                allow_exact_matches=False, direction="backward").set_index("timestamp")
        feat["gas_price"] = matched["henry_hub"]
        line = scarcity_line(feat["gas_price"], CFG["floor"])
    else:
        line = CFG["threshold"]
    feat["spike"] = (df["price"] > line).astype(float).where(df["price"].notna())
    feat["raw_load"] = df["load"]
    table = feat.dropna().copy()
    table.index.name = "timestamp"
    table["zone"] = zone
    return table.reset_index()


def check_houston(table, features):
    path = f"{RUN}/model_table.csv"
    if not os.path.exists(path):
        print("  (no model_table.csv to check Houston against)")
        return
    ref = pd.read_csv(path, parse_dates=["timestamp"])
    m = ref.merge(table, on="timestamp", suffixes=("_ref", ""))
    worst = max(np.abs(m[f"{c}_ref"] - m[c]).max() for c in features)
    same_label = (m["spike_ref"] == m["spike"]).mean()
    print(f"  Houston check vs {path}: {len(m)} of {len(ref)} rows shared, largest feature difference "
          f"{worst:.4f}, labels agree on {same_label:.2%}")


# ---- 2. Inputs for the models -----------------------------------------------------------------------------------------
def prepare(tables, held, train_end, features):
    """Feature matrix for every zone. Load features are divided by the zone's mean load over the data the models may
    see for that zone: training zones up to train_end, the held-out zone only its adapt window."""
    parts = []
    for zone, t in tables.items():
        t = t.copy()
        if zone == held:
            window = adapt_mask(t, train_end)
            scale = t.loc[window, "raw_load"].mean()
        else:
            scale = t.loc[t["timestamp"] <= train_end, "raw_load"].mean()
        t[LOAD_FEATURES] = t[LOAD_FEATURES] / scale
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def adapt_mask(t, train_end):
    start = train_end + pd.Timedelta(days=1) - pd.Timedelta(days=ADAPT_DAYS)
    return ((t["timestamp"] > start) & (t["timestamp"] <= train_end + pd.Timedelta(hours=23))).to_numpy()


class Data:
    """Everything one held-out experiment needs, as arrays the worker processes can share."""
    def __init__(self, tables, held, train_end, score_end, features):
        df = prepare(tables, held, train_end, features)
        is_held = (df["zone"] == held).to_numpy()
        day_end = train_end + pd.Timedelta(hours=23)
        train = (~is_held) & (df["timestamp"] <= day_end).to_numpy()
        self.adapt = np.flatnonzero(is_held & np.concatenate([adapt_mask(tables[z], train_end) if z == held
                                                              else np.zeros(len(tables[z]), bool) for z in tables]))
        after = (df["timestamp"] > day_end).to_numpy().copy()
        if score_end is not None:
            after &= (df["timestamp"] <= score_end + pd.Timedelta(hours=23)).to_numpy()
        self.score = np.flatnonzero(is_held & after)
        self.train = np.flatnonzero(train)
        X = df[features].to_numpy(dtype=np.float64)
        for j, c in enumerate(features):
            if c.startswith("price"):
                X[:, j] = np.sign(X[:, j]) * np.log1p(np.abs(X[:, j]))
        mu, sd = X[self.train].mean(0), X[self.train].std(0) + 1e-8
        self.X = torch.tensor((X - mu) / sd, dtype=torch.float32)
        self.X_raw = df[features]
        self.y = df["spike"].to_numpy()
        self.Y = torch.tensor(self.y, dtype=torch.float32)
        self.timestamp = df["timestamp"].to_numpy()
        # Training zones as contiguous blocks, for drawing random ADAPT_DAYS-long stretches as Reptile tasks
        self.blocks = []
        for z in tables:
            if z == held:
                continue
            rows = np.flatnonzero((df["zone"] == z).to_numpy() & train)
            self.blocks.append((rows, df["timestamp"].to_numpy()[rows].astype("datetime64[h]").astype(np.int64)))
        ytr = self.y[self.train]
        self.pos_weight = torch.tensor(float(np.sqrt((1 - ytr.mean()) / ytr.mean())))
        self.n_features = len(features)


DATA = None   # set in the parent before the worker processes start (they inherit it)


def new_net(n):
    return nn.Sequential(nn.Linear(n, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))


def sgd_steps(net, base_state, rows, lr, steps, loss_fn):
    net.load_state_dict(base_state)
    if steps:
        opt = torch.optim.SGD(net.parameters(), lr=lr)
        x, y = DATA.X[rows], DATA.Y[rows]
        for _ in range(steps):
            opt.zero_grad()
            loss_fn(net(x).squeeze(1), y).backward()
            opt.step()
    return net


def random_window(rng):
    rows, hours = DATA.blocks[rng.integers(len(DATA.blocks))]
    span = ADAPT_DAYS * 24
    if hours[-1] - hours[0] <= span:
        return rows
    start = rng.integers(hours[0], hours[-1] - span)
    lo, hi = np.searchsorted(hours, [start, start + span])
    return rows[lo:hi]


def train_reptile(lr, steps, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=DATA.pos_weight)
    net, fast = new_net(DATA.n_features), new_net(DATA.n_features)
    for it in range(META_ITERS):
        eps = META_STEP * (1 - it / META_ITERS)
        base = {k: v.detach().clone() for k, v in net.state_dict().items()}
        avg = {k: torch.zeros_like(v) for k, v in base.items()}
        for _ in range(META_BATCH):
            sgd_steps(fast, base, random_window(rng), lr, steps, loss_fn)
            for k, v in fast.state_dict().items():
                avg[k] += v / META_BATCH
        net.load_state_dict({k: base[k] + eps * (avg[k] - base[k]) for k in base})
    return net


def train_plain(epochs, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=DATA.pos_weight)
    net = new_net(DATA.n_features)
    opt = torch.optim.Adam(net.parameters(), lr=PLAIN_LR)
    rows = DATA.train.copy()
    for _ in range(epochs):
        rng.shuffle(rows)
        for i in range(0, len(rows), PLAIN_BATCH):
            b = rows[i:i + PLAIN_BATCH]
            opt.zero_grad()
            loss_fn(net(DATA.X[b]).squeeze(1), DATA.Y[b]).backward()
            opt.step()
    return net


@torch.no_grad()
def scores(net, base_state, lr, steps):
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=DATA.pos_weight)
    fast = new_net(DATA.n_features)
    with torch.enable_grad():
        sgd_steps(fast, base_state, DATA.adapt, lr, steps, loss_fn)
    return torch.sigmoid(fast(DATA.X[DATA.score]).squeeze(1)).numpy()


def pr(p):
    return average_precision_score(DATA.y[DATA.score], p)


# Worker jobs (run in child processes)
def job_tune_meta(args):
    lr, k = args
    net = train_reptile(lr, k, 0)
    return lr, k, pr(scores(net, net.state_dict(), lr, k))


def job_tune_plain(epochs):
    net = train_plain(epochs, 0)
    st = net.state_dict()
    no = pr(scores(net, st, 0, 0))
    ft = {(lr, k): pr(scores(net, st, lr, k)) for lr in INNER_LRS for k in INNER_STEPS}
    return epochs, no, ft


def job_seed(args):
    seed, meta_lr, meta_k, plain_ep, ft_lr, ft_k = args
    meta = train_reptile(meta_lr, meta_k, seed)
    plain = train_plain(plain_ep, seed)
    ms, ps = meta.state_dict(), plain.state_dict()
    return seed, {"meta_net_adapted": scores(meta, ms, meta_lr, meta_k),
                  "meta_net_no_adapt": scores(meta, ms, 0, 0),
                  "plain_net_tuned": scores(plain, ps, ft_lr, ft_k),
                  "plain_net_no_adapt": scores(plain, ps, 0, 0)}


def forest(rows, seed=0):
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=WORKERS, random_state=seed)
    y = DATA.y[rows]
    if y.sum() == 0:
        return np.zeros(len(DATA.score))
    rf.fit(DATA.X_raw.iloc[rows], y)
    return rf.predict_proba(DATA.X_raw.iloc[DATA.score])[:, 1]


def persistence():
    x = DATA.X_raw.iloc[DATA.score]
    if CFG["label"] == SCARCITY:
        return np.clip(x["price_lag1"].values / scarcity_line(x["gas_price"].values, CFG["floor"]) / 10, 0, 1)
    return np.clip(x["price_lag1"].values / 1000, 0, 1)


# ---- 3. Run ------------------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    gas = pd.read_csv(GAS_FILE, parse_dates=["date"]).sort_values("date") if CFG["label"] == SCARCITY else None
    z = zone_hourly()
    tables = {zone: zone_table(z, zone, gas) for zone in ZONE_LOAD}
    features = [c for c in tables["HOUSTON"].columns if c not in ("timestamp", "spike", "zone", "raw_load")]
    print(f"{RUN}, adapt window {ADAPT_DAYS} days, {len(features)} features")
    check_houston(tables["HOUSTON"], features)
    summary_rates = []
    for zone, t in tables.items():
        tr, te = t[t["timestamp"] <= TRAIN_END + pd.Timedelta(hours=23)], t[t["timestamp"] > TRAIN_END + pd.Timedelta(hours=23)]
        summary_rates.append({"zone": zone, "train_rate": round(tr["spike"].mean(), 4),
                              "test_rate": round(te["spike"].mean(), 4), "test_hours": len(te)})
    rates = pd.DataFrame(summary_rates)
    rates.to_csv(f"{OUT}/zone_base_rates.csv", index=False)
    print(rates.to_string(index=False))
    ctx = get_context("fork")

    # Settings: North held out, train on the other zones through 2022, adapt on North's last days of 2022, score 2023
    DATA = Data(tables, TUNE_ZONE, TUNE_END, TRAIN_END, features)
    with ctx.Pool(WORKERS * 2) as pool:
        meta_tune = pool.map(job_tune_meta, [(lr, k) for lr in INNER_LRS for k in INNER_STEPS])
        plain_tune = pool.map(job_tune_plain, PLAIN_EPOCHS)
    log = [{"model": "meta_net", "setting": f"lr={lr}, steps={k}", "val_2023_north_pr_auc": round(s, 4)}
           for lr, k, s in meta_tune]
    _, META_LR, META_K = max((s, lr, k) for lr, k, s in meta_tune)
    for ep, no, ft in plain_tune:
        log.append({"model": "plain_net", "setting": f"epochs={ep}, no adapt", "val_2023_north_pr_auc": round(no, 4)})
    best_ep = max(plain_tune, key=lambda r: r[1])
    PLAIN_EP = best_ep[0]
    for (lr, k), s in best_ep[2].items():
        log.append({"model": "plain_net fine-tuned", "setting": f"epochs={PLAIN_EP}, lr={lr}, steps={k}",
                    "val_2023_north_pr_auc": round(s, 4)})
    FT_LR, FT_K = max(best_ep[2], key=best_ep[2].get)
    pd.DataFrame(log).to_csv(f"{OUT}/tuning_2023.csv", index=False)
    print(f"Chosen on 2023: meta lr={META_LR} K={META_K}; plain epochs={PLAIN_EP}, fine-tune lr={FT_LR} K={FT_K}"
          f"  ({time.time() - t0:.0f}s)")

    results, seed_rows, gaps = [], [], []
    for held in HELD_OUT:
        DATA = Data(tables, held, TRAIN_END, None, features)
        with ctx.Pool(WORKERS * 2) as pool:
            out = pool.map(job_seed, [(s, META_LR, META_K, PLAIN_EP, FT_LR, FT_K) for s in SEEDS])
        y = DATA.y[DATA.score]
        preds = pd.DataFrame({"timestamp": DATA.timestamp[DATA.score], "spike": y})
        nets = list(out[0][1])
        for seed, ps in out:
            for name, p in ps.items():
                preds[f"{name}_seed{seed}"] = p
                seed_rows.append({"held_out": held, "seed": seed, "model": name, "test_pr_auc": round(pr(p), 4)})
        for name in nets:
            preds[name] = preds[[f"{name}_seed{s}" for s in SEEDS]].mean(axis=1)
        # Forests: other zones, adapt window only, and the held-out zone's own 2019-2023 (reference)
        preds["forest_other_zones"] = forest(DATA.train)
        preds["forest_window_only"] = forest(DATA.adapt)
        zone_of = pd.concat([t["zone"] for t in tables.values()], ignore_index=True).to_numpy()
        ts = DATA.timestamp
        own_hist = np.flatnonzero((zone_of == held) & (ts <= np.datetime64(TRAIN_END + pd.Timedelta(hours=23))))
        preds["forest_own_history"] = forest(own_hist)
        preds["persistence"] = persistence()
        preds.to_csv(f"{OUT}/test_predictions_{held}.csv", index=False)

        # Noise check: resample the held-out zone's test hours in whole weeks, gap of each model to plain_net_tuned
        week = ((preds["timestamp"] - preds["timestamp"].min()).dt.days // 7).to_numpy()
        wk = np.unique(week)
        by_week = {w: np.flatnonzero(week == w) for w in wk}
        rng = np.random.default_rng(0)
        samples = [np.concatenate([by_week[w] for w in rng.choice(wk, size=len(wk))]) for _ in range(BOOT)]
        samples = [s for s in samples if y[s].sum() > 0]
        models = nets + ["forest_other_zones", "forest_window_only", "forest_own_history", "persistence"]
        ref = preds["plain_net_tuned"].to_numpy()
        for name in models:
            p = preds[name].to_numpy()
            r = {"held_out": held, "model": name, "base_rate": round(y.mean(), 4)}
            if name in nets:
                s = [x["test_pr_auc"] for x in seed_rows if x["held_out"] == held and x["model"] == name]
                r["test_pr_auc_seed_mean"], r["test_pr_auc_seed_sd"] = round(np.mean(s), 4), round(np.std(s, ddof=1), 4)
            r["test_pr_auc"] = round(pr(p), 4)
            r["lift"] = round(r["test_pr_auc"] / y.mean(), 2)
            if name != "plain_net_tuned":
                d = [average_precision_score(y[s], p[s]) - average_precision_score(y[s], ref[s]) for s in samples]
                lo, hi = np.percentile(d, [2.5, 97.5])
                r["minus_plain_tuned"], r["gap_95_low"], r["gap_95_high"] = round(np.mean(d), 4), round(lo, 4), round(hi, 4)
                r["vs_plain_tuned"] = "better" if lo > 0 else "worse" if hi < 0 else "too small to call"
            results.append(r)
        print(f"\nHeld out {held}: {len(y)} test hours, base rate {y.mean():.3f}  ({time.time() - t0:.0f}s)")
        print(pd.DataFrame([r for r in results if r["held_out"] == held]).drop(columns="held_out").to_string(index=False))

    pd.DataFrame(results).to_csv(f"{OUT}/results.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(f"{OUT}/by_seed.csv", index=False)
    print(f"\nSaved to {OUT}/  ({time.time() - t0:.0f}s)")
