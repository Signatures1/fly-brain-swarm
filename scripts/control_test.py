"""
Week 3 step 7b: can the brain + fixed decoder produce the actions a drone needs? (no training)
For each target action (forward, turn left, ...) it searches for the 16 encoder values that bring
the decoded action closest to the target, holding those inputs constant for 3 decisions.
The best inputs are then re-tested on 64 fresh brains (spike noise differs per brain).
If a target can't be reached, the limit is the brain/decoder, not MAPPO training.
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]                  #project root folder (fly-brain-swarm)
sys.path.insert(0, str(ROOT / "scripts"))                   #lets python find the brains in scripts/

from lif_numpy import FlyBrainLIF                           #spiking brain
from rate_brain import FlyBrainRate                         #rate brain

FOLDER = ROOT / "data" / "subcircuits" / "io_n2000"         #subcircuit from build_subcircuit.py
NEURONS = ROOT / "configs" / "neurons.json"                 #chosen inputs/outputs
RATE_MAX = 200.0                                            #same input range as brain_env.py (0..200 Hz)
DECISION_MS = 1000.0 * 5 / 48                               #brain time per decision (~104.2 ms)
POP = 64                                                    #candidate inputs tested at once (one brain each)
GENS = 12                                                   #search rounds per target
ELITE = 8                                                   #best candidates kept each round

#target actions [forward, sideways, turn], each -1..1
TARGETS = {"forward":       [1.0, 0.0, 0.0],
           "turn left":     [0.0, 0.0, 1.0],
           "turn right":    [0.0, 0.0, -1.0],
           "forward+left":  [1.0, 0.0, 1.0],
           "forward+right": [1.0, 0.0, -1.0],
           "stop":          [0.0, 0.0, 0.0]}

def decoded_actions(brain, out_idx, W, b, enc):
    """Hold encoder values constant for 3 decisions & return the decoded action of each decision.

    Args:
        brain: FlyBrainLIF or FlyBrainRate with inputs already set (POP brains)
        out_idx: subcircuit indices of the output DNs
        W, b: fixed decoder from configs/decoder_{model}.json
        enc: encoder values to test, shape (POP, 16), each -1..1

    Returns:
        actions, shape (3 decisions, POP, 3), each -1..1: [forward, sideways, turn]
    """
    brain.reset()                                                       #every candidate starts from rest
    rates = (enc + 1.0) / 2.0 * RATE_MAX                                #-1..1 -> 0..200 Hz (same as brain_env.py)
    acts = []

    for _ in range(3):
        counts = brain.run(DECISION_MS, rates)                          #spikes per neuron this decision
        dn_hz = counts[:, out_idx] / (DECISION_MS / 1000.0)             #DN spikes -> Hz
        acts.append(np.tanh(dn_hz @ W.T + b))                           #same decoder as brain_env.py

    return np.array(acts)

def search(brain, out_idx, W, b, target, rng):
    """Find the encoder values whose decoded action is closest to the target.

    Each round: test POP candidates, keep the ELITE closest, draw the next candidates around them.

    Args:
        brain, out_idx, W, b: same as decoded_actions()
        target: wanted action, shape (3,)
        rng: random generator for the candidates

    Returns:
        best encoder values found, shape (16,)
    """
    mean, std = np.zeros(16), np.full(16, 0.6)                          #start: candidates spread around 0
    best_err, best_enc = np.inf, None                                   #closest so far: none yet (inf = any candidate beats it)

    for _ in range(GENS):
        enc = np.clip(mean + std * rng.standard_normal((POP, 16)), -1, 1)   #POP candidates, each 16 encoder values
        acts = decoded_actions(brain, out_idx, W, b, enc)               #actions of every candidate, shape (3 decisions, POP, 3)

        steady = acts[1:].mean(0)                                       #average of decisions 2 & 3 (after settling)
        err = np.linalg.norm(steady - target, axis=1)                   #distance to the target per candidate
        order = np.argsort(err)[:ELITE]                                 #the closest candidates

        if err[order[0]] < best_err:                                    #does this rounds closest beats the best so far?
            best_err, best_enc = err[order[0]], enc[order[0]]           #keep its error & encoder values

        mean, std = enc[order].mean(0), enc[order].std(0) + 0.05        #next round: search around the best ones

    return best_enc

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="check which actions the brain + decoder can produce")
    parser.add_argument("--model", default="both", choices=["spike", "rate", "both"])
    args = parser.parse_args()

    with open(NEURONS) as f:
        io = json.load(f)
    inputs = [i for g in io["inputs"].values() for i in g]              #16 input IDs (flat)
    outputs = io["outputs"]["left"] + io["outputs"]["right"]            #32 output DN IDs

    for model in (["rate", "spike"] if args.model == "both" else [args.model]):
        with open(ROOT / "configs" / f"decoder_{model}.json") as f:
            dec = json.load(f)
        W, b = np.array(dec["W"]), np.array(dec["b"])                   #fixed calibrated decoder

        if model == "spike":
            brain = FlyBrainLIF(FOLDER, n_brains=POP, dt=0.2, seed=0)   #same settings (brain_env.py)
        else:
            brain = FlyBrainRate(FOLDER, n_brains=POP, dt=1.0)
        brain.set_inputs(inputs)
        out_idx = np.array([brain.flyid2i[o] for o in outputs])         #DNs as subcircuit indices

        rng = np.random.default_rng(0)
        start = time.time()
        print(f"{model}: [forward, sideways, turn]")
        print(f"{'target':>14} {'wanted':>18} {'reached (steady)':>22} {'noise (std)':>22} {'1st decision':>22} {'error':>6}")
        for name, target in TARGETS.items():
            enc = search(brain, out_idx, W, b, np.array(target), rng)
            acts = decoded_actions(brain, out_idx, W, b, np.tile(enc, (POP, 1)))    #re-test: same inputs on 64 fresh brains
            steady = acts[1:].mean((0, 1))                              #average action of decisions 2 & 3
            noise = acts[1:].std((0, 1))                                #spread per decision (spike noise; 0 for rate)
            first = acts[0].mean(0)                                     #average action in the 1st decision (from rest)
            err = np.linalg.norm(steady - np.array(target))             #distance to the target (0 = exact)
            fmt = lambda a: "[" + ", ".join(f"{x:5.2f}" for x in a) + "]"
            print(f"{name:>14} {fmt(target):>18} {fmt(steady):>22} {fmt(noise):>22} {fmt(first):>22} {err:>6.2f}")
        print(f"   ({time.time() - start:.0f} s)\n")