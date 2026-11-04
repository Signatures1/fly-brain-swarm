"""
Build a smaller fly-brain subcircuit (Week 1).
The full brain is too slow for RL -> this keeps the N neurons most strongly
connected downstream from the input (seed) neurons, & saves them in the same
format as the original Shiu et al. files.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]                      #project root folder (fly-brain-swarm)
BRAIN = ROOT / "external" / "Drosophila_brain_model"            #cloned Shiu et al. brain model repo
PATH_COMP = BRAIN / "2023_03_23_completeness_630_final.csv"     #neuron list (one row per neuron, row order = index)
PATH_CON = BRAIN / "2023_03_23_connectivity_630_final.parquet"  #connection list (who connects to whom & how strongly)
OUT_ROOT = ROOT / "data" / "subcircuits"                        #where the smaller subcircuits are saved

#placeholder input neurons (sugar-sensing neurons from the Shiu et al. example notebook)
SEEDS_SUGAR = [
    720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345,
    720575940617000768, 720575940630797113, 720575940632889389, 720575940621754367,
    720575940621502051, 720575940640649691, 720575940639332736, 720575940616885538,
    720575940639198653, 720575940620900446, 720575940617937543, 720575940632425919,
    720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
    720575940611875570,
]

def load_connectome():
    """Load the full fly-brain neuron table & connection table.

    Returns:
        df_comp: neuron table (index = FlyWire ID, row order = neuron index)
        df_con: connection table (pre index, post index, weight, ...)
    """
    df_comp = pd.read_csv(PATH_COMP, index_col=0)   #neuron table (indexed by FlyWire ID)
    df_con = pd.read_parquet(PATH_CON)              #connection table (pre index, post index, weight)
    return df_comp, df_con

def select_neurons(df_con, seed_idx, size, batch_frac=0.25):
    """Start from the seeds & keep adding the neurons they talk to the most, until we have "size" neurons.

    Args:
        df_con: full connection table (from load_connectome)
        seed_idx: big-brain indices of the input (seed) neurons
        size: how many neurons to keep in total
        batch_frac: how many to add per round, as a fraction of the current group (0.25 = 25%)

    Returns:
        sorted big-brain indices of every kept neuron
    """
    pre = df_con["Presynaptic_Index"].to_numpy()                        #"from" neuron of every connection
    post = df_con["Postsynaptic_Index"].to_numpy()                      #"to" neuron of every connection
    w = np.abs(df_con["Excitatory x Connectivity"].to_numpy()).astype(float)  #how strong each connection is (abs so negative also count)
    n_total = int(max(pre.max(), post.max())) + 1                       #total neurons in the whole brain (~127k)

    selected = np.zeros(n_total, dtype=bool)                            #one True/False per neuron, True = in the small brain
    selected[seed_idx] = True                                           #seeds are in from the start

    while selected.sum() < size:                                        #keep going until we have enough neurons
        mask = selected[pre] & ~selected[post]                          #only connections going from this group to a neuron NOT in it yet
        if not mask.any():
            break                                                       #nothing new to add, stop early
        score = np.bincount(post[mask], weights=w[mask], minlength=n_total)  #for every outside neuron, add up how much input it gets from this group
        remaining = size - int(selected.sum())                          #how many remaining neurons needed
        k = min(remaining, max(50, int(batch_frac * selected.sum())), int((score > 0).sum()))  #how many to add this round (~25% of group, at least 50, never more than needed)
        best = np.argpartition(-score, k - 1)[:k]                       #pick the k outside neurons with the highest score
        selected[best] = True                                           #add them to our group

    return np.flatnonzero(selected)                                     #give back the index of every neuron we kept

def build(size, seeds=SEEDS_SUGAR, df_comp=None, df_con=None, out_root=OUT_ROOT):
    """Make a small brain with "size" neurons & save it in the same format as the original.

    Args:
        size: how many neurons to keep
        seeds: FlyWire IDs of the input neurons (default: sugar placeholder)
        df_comp, df_con: full brain tables (loaded here if not given)
        out_root: parent folder for the output (default: data/subcircuits)

    Returns:
        out: folder the subcircuit was saved to (e.g. data/subcircuits/n1000)
        n: number of neurons kept
        m: number of connections kept
    """
    if df_comp is None or df_con is None:
        df_comp, df_con = load_connectome()                              #only load the big brain if it wasn't given

    flyid2i = {f: i for i, f in enumerate(df_comp.index)}                #FlyWire ID -> big-brain index
    seed_idx = np.array([flyid2i[s] for s in seeds])                     #seeds as big-brain indices
    keep = select_neurons(df_con, seed_idx, size)                        #pick the neurons to keep

    old2new = np.full(len(df_comp), -1)                                  #translation table, -1 = not kept
    old2new[keep] = np.arange(len(keep))                                 #kept neurons get new numbers 0..N-1

    pre_new = old2new[df_con["Presynaptic_Index"].to_numpy()]            #new "from" number for every connection
    post_new = old2new[df_con["Postsynaptic_Index"].to_numpy()]          #new "to" number for every connection
    both_kept = (pre_new >= 0) & (post_new >= 0)                         #only connections inside the small brain

    sub_comp = df_comp.iloc[keep]                                        #small neuron table
    sub_con = df_con[both_kept].copy()                                   #small connection table
    sub_con["Presynaptic_Index"] = pre_new[both_kept]                    #swap in the new numbers
    sub_con["Postsynaptic_Index"] = post_new[both_kept]

    out = out_root / f"n{len(keep)}"                                     #output folder (ex: data/subcircuits/n1000)
    out.mkdir(parents=True, exist_ok=True)                               
    sub_comp.to_csv(out / "completeness.csv")                            #save neurons (same format)
    sub_con.to_parquet(out / "connectivity.parquet")                     #save connections (same format)
    return out, len(keep), len(sub_con)                                  #folder, neuron count, connection count

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="build a smaller fly-brain subcircuit")    
    parser.add_argument("--size", type=int, default=1000, help="how many neurons to keep")  
    args = parser.parse_args()

    out, n, m = build(args.size)                                         #build + save the small brain
    print(f"saved {n} neurons, {m} connections -> {out}")