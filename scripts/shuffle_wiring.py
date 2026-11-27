"""
Random-wiring control brain (Week 5).
Copies the io_n2000 subcircuit but sends every connection to a random target neuron.
Same 2000 neurons, same number of connections, same weights & each neuron keeps its outgoing connections;
only WHO receives them changes. Tests if the real fly wiring matters.
"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "subcircuits" / "io_n2000"              #real wiring
DST = ROOT / "data" / "subcircuits" / "io_n2000_shuffled"     #random-wiring copy

if __name__ == "__main__":
    DST.mkdir(parents=True, exist_ok=True)
    shutil.copy(SRC / "completeness.csv", DST / "completeness.csv")         #same neuron list (same IDs & order)

    con = pd.read_parquet(SRC / "connectivity.parquet")                     #one row per connection
    rng = np.random.default_rng(0)                                          #fixed seed -> same shuffled brain every time
    perm = rng.permutation(len(con))                                        #random new order for targets

    con["Postsynaptic_Index"] = con["Postsynaptic_Index"].to_numpy()[perm]  #send each connection to a random target
    con["Postsynaptic_ID"] = con["Postsynaptic_ID"].to_numpy()[perm]        #keep ID column matching index
    con.to_parquet(DST / "connectivity.parquet")

    same = (con["Presynaptic_Index"] == con["Postsynaptic_Index"]).sum()    #self-connections created by chance
    print(f"{len(con)} connections shuffled -> {DST} | self-connections: {same}")