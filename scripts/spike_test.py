"""
Week 3 step 2 part 3: do the output DNs spike when the inputs are driven?
Runs io_n2000 for 1 s in 4 cases (no input, all, left only, right only)
& prints the firing rate of the left & right output DNs.
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]              #project root folder (fly-brain-swarm)
sys.path.insert(0, str(ROOT / "scripts"))               #lets python find files in scripts/

from lif_numpy import FlyBrainLIF                       #the fast brain simulator

FOLDER = ROOT / "data" / "subcircuits" / "io_n2000"     #subcircuit from build_subcircuit.py
RATE_HZ = 150.0                                         #input rate (same default as Shiu et al.)
RUN_MS = 1000.0                                         #1 s of brain time per case

def dn_rates(brain, rates, out_idx):
    """Run the brain for 1 s & return the firing rate of each output DN.

    Args:
        brain: FlyBrainLIF with inputs already set
        rates: input rate for every input neuron, shape (n_inputs,)
        out_idx: subcircuit indices of the output DNs

    Returns:
        firing rate (Hz) of each output DN, shape (n_outputs,)
    """
    brain.reset()                                       #fresh start for every case
    counts = brain.run(RUN_MS, rates[None, :])          #spike counts, shape (1 brain, n neurons)
    return counts[0, out_idx] / (RUN_MS / 1000)         #spikes -> Hz

if __name__ == "__main__":
    with open(ROOT / "configs" / "neurons.json") as f:
        io = json.load(f)

    groups = list(io["inputs"].keys())                                  #16 input groups, ex: OCG01a_left
    inputs = [i for g in groups for i in io["inputs"][g]]               #flat list of input IDs
    is_left = np.array([("left" in g) for g in groups for _ in io["inputs"][g]])   #True for left-side inputs

    brain = FlyBrainLIF(FOLDER, n_brains=1)
    brain.set_inputs(inputs)
    out_left = np.array([brain.flyid2i[o] for o in io["outputs"]["left"]])    #left DNs as subcircuit indices
    out_right = np.array([brain.flyid2i[o] for o in io["outputs"]["right"]])  #right DNs as subcircuit indices

    cases = {
        "no input": np.zeros(len(inputs)),
        "all inputs": np.full(len(inputs), RATE_HZ),
        "left only": np.where(is_left, RATE_HZ, 0.0),
        "right only": np.where(~is_left, RATE_HZ, 0.0),
    }
    for name, rates in cases.items():
        l = dn_rates(brain, rates, out_left)
        r = dn_rates(brain, rates, out_right)
        print(f"{name:>10}: left DNs {l.mean():6.1f} Hz ({(l > 0).sum():>2}/16 active) | "
              f"right DNs {r.mean():6.1f} Hz ({(r > 0).sum():>2}/16 active)")