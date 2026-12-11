# Meta-learning experiment: each calendar month is a task.
#
# Question: if a model has learned, across many past months, how to adapt quickly to a new month, does it predict the
# rest of a month better after seeing only that month's first week than a model that was simply trained on all past
# hours and then fine-tuned on the same week?
#
#   Task         one calendar month (operating day, so hour-ending midnight belongs to the day before)
#   Adapt week   days 1 to 7 of the month (about 168 hours); the model takes K plain gradient steps on these hours
#   Scored hours day 8 to the end of the month; every model is scored on exactly these hours
#   Meta-train   the months of 2019 to 2023 (training years); test = every month from January 2024 on
#
# Models (all scored on the same day-8-onward hours of the test months):
#   meta_net_adapted   small net trained with Reptile (Nichol, Achiam and Schulman, 2018), then K steps on the week
#   meta_net_no_week   the same Reptile starting point with no adaptation (shows what the week itself adds)
#   plain_net_tuned    the same net trained the normal way on all 2019-2023 hours, then fine-tuned on the week
#   plain_net_no_week  that plain net with no fine-tuning
#   random_forest      the forest from train_models.py, unchanged (it never sees the week)
#   persistence        last hour's price, from train_models.py
#
# Reptile, briefly: start from shared weights; pick a few past months; for each, copy the weights and take K gradient
# steps on a random 7-day stretch of that month; then move the shared weights a little toward the average of the
# adapted copies. Repeated thousands of times, this finds a starting point from which K steps on one week work well.
#
# Settings (inner learning rate and K for both nets, and training length for the plain net) are chosen once on 2023:
# train on 2019 to 2022, score the 2023 months the same way, keep the best, then retrain on all of 2019 to 2023.
# The plain net gets the same search over fine-tuning learning rate and K as the meta net, so neither is favoured.
#
# Run after build_model_table.py and train_models.py:   python meta_months.py [100 | scarcity]
# Outputs go to <run folder>/meta_months/.

import os
import sys
import copy
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score

from run_config import parse_run

RUN = parse_run()["run"]
TABLE = f"{RUN}/model_table.csv"
BASELINES = f"{RUN}/test_predictions.csv"
OUT = f"{RUN}/meta_months"

SEEDS = [0, 1, 2, 3, 4]
ADAPT_DAYS = 7
MIN_ADAPT_HOURS = 96           # needs at least 4 days of week-1 hours (Dec 2025 has 121: missing data early that month)
HIDDEN = 64
META_ITERS = 4000              # Reptile outer steps
META_BATCH = 5                 # months per outer step
META_STEP = 0.5                # outer step size, falls linearly to 0
PLAIN_LR = 1e-3                # Adam, plain net
PLAIN_BATCH = 256
TUNE_SEED = 0
INNER_LRS = [0.003, 0.01, 0.03, 0.1]
INNER_STEPS = [5, 20]
PLAIN_EPOCHS = [3, 10, 30]
BOOT = 2000

torch.set_num_threads(1)       # the net is tiny; one thread is faster than many


# ---- Data -----------------------------------------------------------------------------------------------------------
df = pd.read_csv(TABLE, parse_dates=["timestamp"])
features = [c for c in df.columns if c not in ("timestamp", "spike", "split")]
op_day = df["timestamp"] - pd.Timedelta(hours=1)          # hour-ending: midnight belongs to the day before
df["month"] = op_day.dt.to_period("M").astype(str)
df["in_week"] = op_day.dt.day <= ADAPT_DAYS

# Prices are heavy-tailed, so compress them with a signed log; then scale with training-year statistics only.
X = df[features].to_numpy(dtype=np.float64)
for j, c in enumerate(features):
    if c.startswith("price"):
        X[:, j] = np.sign(X[:, j]) * np.log1p(np.abs(X[:, j]))
train_rows = (df["split"] == "train").to_numpy()
mu, sd = X[train_rows].mean(0), X[train_rows].std(0) + 1e-8
X = torch.tensor((X - mu) / sd, dtype=torch.float32)
Y = torch.tensor(df["spike"].to_numpy(), dtype=torch.float32)

y_train = df.loc[train_rows, "spike"]
POS_WEIGHT = torch.tensor(float(np.sqrt((1 - y_train.mean()) / y_train.mean())))   # same for every net


def months_in(rows_mask):
    """Each month's row positions, its adapt-week positions and its day-8-onward positions."""
    out = {}
    for m, g in df[rows_mask].groupby("month"):
        idx = g.index.to_numpy()
        wk = idx[g["in_week"].to_numpy()]
        rest = idx[~g["in_week"].to_numpy()]
        if len(wk) >= MIN_ADAPT_HOURS and len(rest) > 0:
            out[m] = {"all": idx, "week": wk, "rest": rest, "days": op_day[idx].dt.normalize().to_numpy()}
    return out


all_train = months_in(df["split"] == "train")
tune_train = {m: v for m, v in all_train.items() if m < "2023-01"}
tune_val = {m: v for m, v in all_train.items() if m >= "2023-01"}
test_months = months_in(df["split"] == "test")


# ---- Model ----------------------------------------------------------------------------------------------------------
def new_net():
    return nn.Sequential(nn.Linear(len(features), HIDDEN), nn.ReLU(),
                         nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))


loss_fn = nn.BCEWithLogitsLoss(pos_weight=POS_WEIGHT)


def adapt(net, rows, lr, steps):
    """K full-batch plain gradient steps on the given hours. Returns a new net; the input net is untouched."""
    net = copy.deepcopy(net)
    if steps == 0:
        return net
    opt = torch.optim.SGD(net.parameters(), lr=lr)
    x, y = X[rows], Y[rows]
    for _ in range(steps):
        opt.zero_grad()
        loss_fn(net(x).squeeze(1), y).backward()
        opt.step()
    return net


@torch.no_grad()
def predict(net, rows):
    return torch.sigmoid(net(X[rows]).squeeze(1)).numpy()


def random_week(month, rng):
    """A random 7-day stretch of a training month (the first week is one of the options)."""
    days = np.unique(month["days"])
    if len(days) <= ADAPT_DAYS:
        return month["all"]
    start = rng.integers(0, len(days) - ADAPT_DAYS + 1)
    keep = np.isin(month["days"], days[start:start + ADAPT_DAYS])
    return month["all"][keep]


def train_reptile(months, lr, steps, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = new_net()
    names = list(months)
    for it in range(META_ITERS):
        eps = META_STEP * (1 - it / META_ITERS)
        base = [p.detach().clone() for p in net.parameters()]
        avg = [torch.zeros_like(p) for p in base]
        for m in rng.choice(names, size=META_BATCH, replace=False):
            fast = adapt(net, random_week(months[m], rng), lr, steps)
            for a, p in zip(avg, fast.parameters()):
                a += p.detach() / META_BATCH
        with torch.no_grad():
            for p, b, a in zip(net.parameters(), base, avg):
                p.copy_(b + eps * (a - b))
    return net


def train_plain(months, epochs, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = np.concatenate([v["all"] for v in months.values()])
    net = new_net()
    opt = torch.optim.Adam(net.parameters(), lr=PLAIN_LR)
    for _ in range(epochs):
        rng.shuffle(rows)
        for i in range(0, len(rows), PLAIN_BATCH):
            b = rows[i:i + PLAIN_BATCH]
            opt.zero_grad()
            loss_fn(net(X[b]).squeeze(1), Y[b]).backward()
            opt.step()
    return net


def score_months(net, months, lr, steps):
    """Adapt on each month's first week, predict its day-8-onward hours. Returns (rows, probabilities)."""
    rows, probs = [], []
    for v in months.values():
        rows.append(v["rest"])
        probs.append(predict(adapt(net, v["week"], lr, steps), v["rest"]))
    return np.concatenate(rows), np.concatenate(probs)


def pooled_pr(rows, p):
    return average_precision_score(Y[rows].numpy(), p)


def best_adaptation(net, months, label, log):
    best = (-1, None, None)
    for lr in INNER_LRS:
        for k in INNER_STEPS:
            s = pooled_pr(*score_months(net, months, lr, k))
            log.append({"model": label, "setting": f"lr={lr}, steps={k}", "val_2023_pr_auc": round(s, 4)})
            if s > best[0]:
                best = (s, lr, k)
    return best


# ---- 1. Choose settings on 2023 -------------------------------------------------------------------------------------
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
log = []
print(f"{RUN}: {len(features)} features, pos_weight {POS_WEIGHT.item():.2f}; months: tune-train {len(tune_train)}, "
      f"2023 {len(tune_val)}, all train {len(all_train)}, test {len(test_months)}")

# Meta net: each (inner lr, K) pair is meta-trained with that same pair, then adapts with it on 2023.
meta_best = (-1, None, None)
for lr in INNER_LRS:
    for k in INNER_STEPS:
        net = train_reptile(tune_train, lr, k, TUNE_SEED)
        s = pooled_pr(*score_months(net, tune_val, lr, k))
        log.append({"model": "meta_net", "setting": f"lr={lr}, steps={k}", "val_2023_pr_auc": round(s, 4)})
        print(f"  meta lr={lr} K={k}: 2023 PR-AUC {s:.3f}  ({time.time() - t0:.0f}s)")
        if s > meta_best[0]:
            meta_best = (s, lr, k)

# Plain net: pick training length with no week, then the fine-tuning lr and K from the same grid.
plain_best_ep, plain_best_s, plain_nets = None, -1, {}
for ep in PLAIN_EPOCHS:
    net = train_plain(tune_train, ep, TUNE_SEED)
    s = pooled_pr(*score_months(net, tune_val, 0, 0))
    log.append({"model": "plain_net", "setting": f"epochs={ep}, no week", "val_2023_pr_auc": round(s, 4)})
    print(f"  plain epochs={ep}: 2023 PR-AUC {s:.3f}")
    plain_nets[ep] = net
    if s > plain_best_s:
        plain_best_ep, plain_best_s = ep, s
ft_best = best_adaptation(plain_nets[plain_best_ep], tune_val, "plain_net fine-tuned", log)

META_LR, META_K = meta_best[1], meta_best[2]
FT_LR, FT_K = ft_best[1], ft_best[2]
pd.DataFrame(log).to_csv(f"{OUT}/tuning_2023.csv", index=False)
print(f"Chosen: meta lr={META_LR} K={META_K} (2023 {meta_best[0]:.3f}); plain epochs={plain_best_ep}, "
      f"fine-tune lr={FT_LR} K={FT_K} (2023 {ft_best[0]:.3f})")


# ---- 2. Retrain on all of 2019-2023 and score the test months, five seeds --------------------------------------------
rest_rows = np.concatenate([v["rest"] for v in test_months.values()])
y_rest = Y[rest_rows].numpy()
month_of = np.concatenate([[m] * len(v["rest"]) for m, v in test_months.items()])
wk1_spike = {m: bool(Y[v["week"]].sum() > 0) for m, v in test_months.items()}

preds = pd.DataFrame({"timestamp": df.loc[rest_rows, "timestamp"].to_numpy(), "month": month_of, "spike": y_rest})
seed_rows = []
for seed in SEEDS:
    meta = train_reptile(all_train, META_LR, META_K, seed)
    plain = train_plain(all_train, plain_best_ep, seed)
    runs = {
        "meta_net_adapted": score_months(meta, test_months, META_LR, META_K)[1],
        "meta_net_no_week": score_months(meta, test_months, 0, 0)[1],
        "plain_net_tuned": score_months(plain, test_months, FT_LR, FT_K)[1],
        "plain_net_no_week": score_months(plain, test_months, 0, 0)[1],
    }
    for name, p in runs.items():
        preds[f"{name}_seed{seed}"] = p
        seed_rows.append({"seed": seed, "model": name, "test_pr_auc": round(average_precision_score(y_rest, p), 4)})
    print(f"  seed {seed}: " + ", ".join(f"{r['model']} {r['test_pr_auc']:.3f}" for r in seed_rows[-4:])
          + f"  ({time.time() - t0:.0f}s)")
by_seed = pd.DataFrame(seed_rows)
by_seed.to_csv(f"{OUT}/by_seed.csv", index=False)

NETS = ["meta_net_adapted", "meta_net_no_week", "plain_net_tuned", "plain_net_no_week"]
for name in NETS:   # seed-averaged probabilities, used for the per-month and noise checks
    preds[name] = preds[[f"{name}_seed{s}" for s in SEEDS]].mean(axis=1)

base = pd.read_csv(BASELINES, parse_dates=["timestamp"])
base = preds[["timestamp"]].merge(base, on="timestamp", how="left")
for name in ["random_forest", "persistence"]:
    assert base[name].notna().all(), f"{name} predictions missing for some scored hours"
    preds[name] = base[name].to_numpy()
preds.to_csv(f"{OUT}/test_predictions.csv", index=False)


# ---- 3. Summaries -----------------------------------------------------------------------------------------------------
MODELS = NETS + ["random_forest", "persistence"]
preds["wk1_spike"] = preds["month"].map(wk1_spike)

# Noise check: resample the scored hours in whole weeks (spikes cluster), as in results_table.py.
week = ((preds["timestamp"] - preds["timestamp"].min()).dt.days // 7).to_numpy()
weeks = np.unique(week)
rows_of_week = {w: np.flatnonzero(week == w) for w in weeks}
rng = np.random.default_rng(0)
samples = [np.concatenate([rows_of_week[w] for w in rng.choice(weeks, size=len(weeks))]) for _ in range(BOOT)]
samples = [s for s in samples if y_rest[s].sum() > 0]


def gap_ci(a, b):
    """PR-AUC of a minus b on the same resampled hours: mean and 95% interval."""
    d = [average_precision_score(y_rest[s], preds[a].to_numpy()[s])
         - average_precision_score(y_rest[s], preds[b].to_numpy()[s]) for s in samples]
    return np.mean(d), np.percentile(d, 2.5), np.percentile(d, 97.5)


def verdict(lo, hi, a, b):
    return f"{a} better" if lo > 0 else f"{b} better" if hi < 0 else "too small to call"


month_rows = []
for m, g in preds.groupby("month"):
    r = {"month": m, "scored_hours": len(g), "spike_hours": int(g["spike"].sum()),
         "week1_spike_hours": int(Y[test_months[m]["week"]].sum())}
    for name in MODELS:
        r[name] = round(average_precision_score(g["spike"], g[name]), 4) if g["spike"].sum() > 0 else np.nan
    month_rows.append(r)
by_month = pd.DataFrame(month_rows)
by_month.to_csv(f"{OUT}/by_month.csv", index=False)

summary = []
for name in MODELS:
    r = {"model": name}
    if name in NETS:
        s = by_seed.loc[by_seed["model"] == name, "test_pr_auc"]
        r["test_pr_auc_seed_mean"], r["test_pr_auc_seed_sd"] = round(s.mean(), 4), round(s.std(), 4)
    r["test_pr_auc"] = round(average_precision_score(y_rest, preds[name]), 4)   # seed-averaged probabilities
    for flag, col in [(True, "pr_auc_week1_had_spike"), (False, "pr_auc_week1_calm")]:
        g = preds[preds["wk1_spike"] == flag]
        r[col] = round(average_precision_score(g["spike"], g[name]), 4)
    r["median_month_pr_auc"] = round(by_month[name].median(), 4)
    r["months_beating_forest"] = int((by_month[name] > by_month["random_forest"]).sum()) if name != "random_forest" else None
    if name != "random_forest":
        d, lo, hi = gap_ci(name, "random_forest")
        r["minus_forest"], r["gap_95_low"], r["gap_95_high"] = round(d, 4), round(lo, 4), round(hi, 4)
        r["vs_forest"] = verdict(lo, hi, name, "forest")
    summary.append(r)
summary = pd.DataFrame(summary)
summary.to_csv(f"{OUT}/results.csv", index=False)

d, lo, hi = gap_ci("meta_net_adapted", "plain_net_tuned")
key = pd.DataFrame([{"comparison": "meta_net_adapted minus plain_net_tuned", "gap": round(d, 4),
                     "gap_95_low": round(lo, 4), "gap_95_high": round(hi, 4),
                     "verdict": verdict(lo, hi, "meta net", "plain net")}])
key.to_csv(f"{OUT}/meta_vs_plain.csv", index=False)

print(f"\nScored hours: {len(y_rest)} (days {ADAPT_DAYS + 1}+ of {len(test_months)} test months), "
      f"spike hours {int(y_rest.sum())}, base rate {y_rest.mean():.3f}; "
      f"{sum(wk1_spike.values())} months had a spike in week 1; {len(samples)} week-block resamples")
print(summary.to_string(index=False))
print(key.to_string(index=False))
print(f"\nSaved to {OUT}/  ({time.time() - t0:.0f}s)")
