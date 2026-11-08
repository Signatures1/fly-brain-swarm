"""
Choose fly-brain input & output neurons (Week 3).
Inputs: visual projection neurons (vision enters central brain), grouped by cell type & side.
Outputs: descending neurons (brain -> body motor commands) most strongly reached from inputs.
Saves choice to data/neurons.json for build_subcircuit.py and brain environment.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import json

ROOT = Path(__file__).resolve().parents[1]              #root folder
BRAIN = ROOT / "external" / "Drosophila_brain_model"    #Shiu et al. brain model
PATH_COMP = BRAIN / "Completeness_783.csv"              #neuron list (783 version, matches annotations)
PATH_CON = BRAIN / "Connectivity_783.parquet"           #connection list (783 version)
PATH_ANN = ROOT / "external" / "flywire_annotations" / "supplemental_files" / "Supplemental_file1_neuron_annotations.tsv"  #FlyWire neuron labels
OUT = ROOT / "configs" / "neurons.json"                 #chosen neurons are saved (committed, not gitignored)                    #chosen neurons are saved

def load():
    """Load the 783 brain model & FlyWire annotations.

    Returns:
        comp: neuron table (index = FlyWire ID, row order = neuron index)
        con: connection table (pre index, post index, weight, ...)
        ann: annotations, only neurons that exist in brain model
    """
    comp = pd.read_csv(PATH_COMP, index_col=0)                  #neuron table
    con = pd.read_parquet(PATH_CON)                             #connection table
    ann = pd.read_csv(PATH_ANN, sep="\t", low_memory=False)     #annotations
    ann = ann[ann["root_id"].isin(comp.index)]                  #drop 0.4% not in model
    return comp, con, ann

def reach_to_targets(con, n, targets):
    """Fraction of each neurons output that reaches the target neurons within 2 synapses.

    Args:
        con: connection table
        n: num of neurons in brain
        targets: indices of target neurons (e.g. descending neurons)

    Returns:
        score per neuron, shape (n,): direct fraction + two-step fraction
    """
    pre = con["Presynaptic_Index"].to_numpy()                               #"from" neuron of every connection
    post = con["Postsynaptic_Index"].to_numpy()                             #"to" neuron of every connection
    w = np.abs(con["Excitatory x Connectivity"].to_numpy()).astype(float)   #synapse count (inhibitory also counts)
    W = sp.csr_matrix((w, (pre, post)), shape=(n, n))                       #W[a, b] = synapses from a to b

    out_total = np.asarray(W.sum(axis=1)).ravel()           #total output synapses of each neuron
    P = sp.diags(1.0 / np.maximum(out_total, 1)) @ W        #row a = fraction of a's output going to each neuron

    is_target = np.zeros(n)
    is_target[targets] = 1.0            #1 = target neuron, 0 = not
    direct = P @ is_target              #fraction going to targets
    two_step = P @ direct               #fraction going to targets through one middle neuron

    return direct + two_step

def reach_from_sources(con, n, sources):
    """How strongly signals injected into source neurons reach every neuron within 2 synapses.

    Args:
        con: connection table
        n: num of neurons in brain
        sources: indices of the source (input) neurons

    Returns:
        score per neuron, shape (n,): one-step + two-step share of the sources output
    """
    pre = con["Presynaptic_Index"].to_numpy()                               #"from" neuron of every connection
    post = con["Postsynaptic_Index"].to_numpy()                             #"to" neuron of every connection
    w = np.abs(con["Excitatory x Connectivity"].to_numpy()).astype(float)   #synapse count (inhibitory also counts)
    W = sp.csr_matrix((w, (pre, post)), shape=(n, n))                       #W[a, b] = synapses from a to b

    out_total = np.asarray(W.sum(axis=1)).ravel()           #total output synapses of each neuron
    P = sp.diags(1.0 / np.maximum(out_total, 1)) @ W        #row a = fraction of a's output going to each neuron (same as reach_to_targets)

    x = np.zeros(n)
    x[sources] = 1.0                    #1 = input neuron, 0 = not
    one_step = P.T @ x                  #P.T flips "a sends to b" into "b receives from a": share each neuron gets from inputs after 1 synapse
    two_step = P.T @ one_step           #pass it on once more: share each neuron gets after 2 synapses

    return one_step + two_step          #total share of the inputs signal reaching each neuron within 2 synapses

if __name__ == "__main__":
    comp, con, ann = load()
    print("neurons:", len(comp), "| connections:", len(con))
    flyid2i = pd.Series(np.arange(len(comp)), index=comp.index)         #FlyWire ID -> neuron index

    vpn = ann[ann.super_class == "visual_projection"].copy()            #input candidates
    dn = ann[ann.super_class == "descending"].copy()                    #output candidates

    score = reach_to_targets(con, len(comp), flyid2i[dn.root_id].to_numpy())   #how strongly each neuron reaches DNs
    vpn["score"] = score[flyid2i[vpn.root_id].to_numpy()]               #score of every VPN

    lr = vpn[vpn.side.isin(["left", "right"])]                          #ignore the few "center" neurons
    by_type = lr.groupby(["cell_type", "side"])["score"].mean().unstack("side").dropna()   #types on BOTH sides only
    by_type["n"] = lr.groupby("cell_type").size()                       #neurons per type (both sides)
    by_type["type_score"] = by_type[["left", "right"]].mean(axis=1)     #average of the two sides
    print(by_type.sort_values("type_score", ascending=False).head(15))  #best 15 VPN types

    #part 5: choose inputs (top 8 VPN types, left + right) & outputs (top 16 DNs per side)
    top_types = by_type.sort_values("type_score", ascending=False).head(8).index.tolist()
    inputs = {}                 #input group name -> FlyWire IDs
    for t in top_types:
        for s in ["left", "right"]:
            ids = lr[(lr.cell_type == t) & (lr.side == s)].root_id.tolist()
            inputs[f"{t}_{s}"] = ids
    in_idx = flyid2i[[i for ids in inputs.values() for i in ids]].to_numpy()   #all input neurons as indices

    reach = reach_from_sources(con, len(comp), in_idx)          #how strongly the inputs reach every neuron
    dn["reach"] = reach[flyid2i[dn.root_id].to_numpy()]         #... & each DN
    outputs = {}
    for s in ["left", "right"]:
        best = dn[dn.side == s].sort_values("reach", ascending=False).head(16)      #16 most reached DNs on this side
        outputs[s] = best.root_id.tolist()
        print(f"\n{s} DNs:", best.cell_type.tolist())

    print("\ninput groups:", len(inputs), "| input neurons:", len(in_idx))
    print("output neurons:", sum(len(v) for v in outputs.values()))

    #part 6: save the choice
    OUT.parent.mkdir(parents=True, exist_ok=True)                       #make configs/ if missing
    result = {
        "data_version": "783",                                          #which FlyWire/Shiu files the IDs belong to
        "method": "inputs: top 8 visual_projection cell types (both sides) by 2-step reach to descending neurons; "
                  "outputs: 16 descending neurons per side most reached from the inputs within 2 synapses",
        "input_types": top_types,                                       #the 8 chosen VPN types (best first)
        "inputs": {k: [int(i) for i in v] for k, v in inputs.items()},  #group name -> FlyWire IDs (int so json can save them)
        "outputs": {s: [int(i) for i in v] for s, v in outputs.items()},    #"left"/"right" -> 16 FlyWire IDs each
    }
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)                                  #indent=2 = readable file
    print("saved ->", OUT)