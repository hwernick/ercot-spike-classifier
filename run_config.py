# Which spike label a run uses, read from the first command-line argument. Every script that reads or writes a run
# folder goes through this, so all of them agree on where the files live.
#
#   python train_models.py            -> price above $100/MWh, saved in data/processed/spike_100 (the default)
#   python train_models.py 200        -> price above $200/MWh, saved in data/processed/spike_200
#   python train_models.py scarcity   -> scarcity hours, saved in data/processed/scarcity_hr18
#
# A scarcity hour is an hour whose Houston price is above 18 times the Henry Hub gas price of the previous trading
# day. 18 MMBtu/MWh is the implied heat rate the ERCOT market monitor (Potomac Economics) uses to define a price
# spike: above it, prices exceed the running cost of virtually every gas plant that is online.

import sys

HEAT_RATE = 18
SCARCITY = "scarcity"
GAS_FILE = "data/processed/henry_hub_daily.csv"


def parse_run(argv=None):
    argv = sys.argv if argv is None else argv
    arg = argv[1] if len(argv) > 1 else "100"
    if arg.strip().lower() == SCARCITY:
        return {"label": SCARCITY, "threshold": None, "run": f"data/processed/scarcity_hr{HEAT_RATE}"}
    threshold = float(arg)
    return {"label": "price", "threshold": threshold, "run": f"data/processed/spike_{int(threshold)}"}
