# Which spike label a run uses, read from the first command-line argument. Every script that reads or writes a run
# folder goes through this, so all of them agree on where the files live.
#
#   python train_models.py            -> price above $100/MWh, saved in data/processed/spike_100 (the default)
#   python train_models.py 200        -> price above $200/MWh, saved in data/processed/spike_200
#   python train_models.py scarcity   -> scarcity hours with a $100 floor, saved in data/processed/scarcity_hr18_floor100
#   python train_models.py scarcity_nofloor
#                                     -> scarcity hours with no floor, saved in data/processed/scarcity_hr18
#
# A scarcity hour is an hour whose Houston price is above 18 times the Henry Hub gas price of the previous trading
# day. 18 MMBtu/MWh is the implied heat rate the ERCOT market monitor (Potomac Economics) uses to define a price
# spike: above it, prices exceed the running cost of virtually every gas plant that is online.
#
# The floor: the market monitor applies 18 x gas to the ERCOT-wide average price, which swings less than the Houston
# zone. With cheap gas (2023 and 2024) 18 x gas fell to about $40, so without a floor most "scarcity" hours were
# ordinary $50 to $90 evening prices. The default scarcity label therefore also requires the price to be above $100,
# so an hour counts only if it is above both 18 x gas and $100.

import sys

import numpy as np

HEAT_RATE = 18
SCARCITY = "scarcity"
SCARCITY_FLOOR = 100
GAS_FILE = "data/processed/henry_hub_daily.csv"


def parse_run(argv=None):
    argv = sys.argv if argv is None else argv
    arg = argv[1] if len(argv) > 1 else "100"
    name = arg.strip().lower()
    if name == SCARCITY:
        return {"label": SCARCITY, "threshold": None, "floor": SCARCITY_FLOOR,
                "run": f"data/processed/scarcity_hr{HEAT_RATE}_floor{SCARCITY_FLOOR}"}
    if name == f"{SCARCITY}_nofloor":
        return {"label": SCARCITY, "threshold": None, "floor": 0, "run": f"data/processed/scarcity_hr{HEAT_RATE}"}
    threshold = float(arg)
    return {"label": "price", "threshold": threshold, "floor": None, "run": f"data/processed/spike_{int(threshold)}"}


def scarcity_line(gas_price, floor):
    """The price an hour has to beat to count as scarcity: 18 x gas, or the floor if that is higher."""
    return np.maximum(HEAT_RATE * gas_price, floor)
