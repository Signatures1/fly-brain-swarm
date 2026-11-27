"""
Week 3 step 5: calibrate fixed decoder (32 output DN rates -> [forward, sideways, turn]).
Drives the brain with random encoder rates, records DN rates per decision (~104 ms), & fits a fixed
linear map: z-score each DN, then the top 3 principal components (PCs) of DN activity become the 3 actions
(PC1 ~ overall DN activity -> forward, PC2 ~ left - right DNs -> turn, PC3 -> sideways), each scaled to std 1.
Saved to configs/decoder_{model}.json (one per brain model, since rate & spike DN rates differ ~2x).
"""

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]                  
sys.path.insert(0, str(ROOT / "scripts"))                   #scripts/

from lif_numpy import FlyBrainLIF                           #spiking brain
from rate_brain import FlyBrainRate                         #rate brain

FOLDER = ROOT / "data" / "subcircuits" / "io_n2000"         #subcircuit  (build_subcircuit.py)
NEURONS = ROOT / "configs" / "neurons.json"                 #chosen inputs/outputs
RATE_MAX = 200.0                                            #same input range (brain_env.py) (0..200 Hz)
DECISION_MS = 1000.0 * 5 / 48                               #brain time per decision (~104.2 ms, decision_steps 5)
MIN_SD = 1.0                                                #DNs whose rate varies less than this (Hz) are treated as dead (weight 0)

def collect(model, rounds, n_brains=8, seed=0, folder=FOLDER):
    """Run the brain with random input rates & record the DN rates of every decision.

    Args:
        model: "spike" or "rate"
        rounds: num of decisions per brain
        n_brains: brains run at once (more samples per round)
        seed: random seed (input rates + spike noise)

    Returns:
        DN rates (Hz), shape (rounds * n_brains, 32): 16 left DNs, then 16 right
    """
    with open(NEURONS) as f:
        io = json.load(f)
    
    inputs = [i for g in io["inputs"].values() for i in g]          #16 input IDs (flat)
    outputs = io["outputs"]["left"] + io["outputs"]["right"]        #32 output DN IDs

    if model == "spike":
        brain = FlyBrainLIF(folder, n_brains=n_brains, dt=0.2, seed=seed)   #same settings (brain_env.py)
    else:
        brain = FlyBrainRate(folder, n_brains=n_brains, dt=1.0)     #rate brain, dt 1 ms (brain_env.py)

    brain.set_inputs(inputs)                                        #16 input neurons the random rates drive
    out_idx = np.array([brain.flyid2i[o] for o in outputs])         #DNs as subcircuit indices

    rng = np.random.default_rng(seed)                               #random for encoder rates (same seed = same samples)
    X = []                                                          #DN rates of every decision, one (n_brains, 32) block per round

    for _ in range(rounds):                                         #brain keeps running between decisions (same as brain_env.py)
        enc = rng.uniform(-1, 1, size=(n_brains, len(inputs)))      #random encoder output, -1..1
        rates = (enc + 1.0) / 2.0 * RATE_MAX                        #-> 0..200 Hz
        counts = brain.run(DECISION_MS, rates)                      #spikes per neuron this decision
        X.append(counts[:, out_idx] / (DECISION_MS / 1000.0))       #DN spikes -> Hz

    return np.concatenate(X)                                        #stack all rounds -> one table, shape (rounds * n_brains, 32)

def fit_decoder(X):
    """Fit the fixed linear decoder from recorded DN rates (z-score + top 3 PCs).

    Args:
        X: DN rates (Hz), shape (samples, 32)

    Returns:
        W: decoder weights, shape (3, 32), rows = [forward, sideways, turn]
        b: decoder bias, shape (3,)
        info: dict with means, stds, alive DNs, explained variance (saved for the report)
    """
    mu, sd = X.mean(0), X.std(0)                                    #mean & spread of each DN
    alive = sd > MIN_SD                                             #True = DN responds to the inputs
    Z = (X[:, alive] - mu[alive]) / sd[alive]                       #z-score: every live DN counts equally

    _, S, Vt = np.linalg.svd(Z, full_matrices=False)                #principal directions of DN activity
    var = S ** 2 / (S ** 2).sum()                                   #share of variance per PC
    pcs = Vt[:3]                                                    #top 3 directions, shape (3, n_alive)

    n_left = int(alive[:16].sum())                                  #live left DNs come first
    overall = Z.mean(1)                                             #average DN activity
    left_right = Z[:, :n_left].mean(1) - Z[:, n_left:].mean(1)      #left DNs - right DNs

    if np.corrcoef(Z @ pcs[0], overall)[0, 1] < 0:
        pcs[0] *= -1                                                #PC1 sign: more DN activity -> forward
    if np.corrcoef(Z @ pcs[1], left_right)[0, 1] < 0:
        pcs[1] *= -1                                                #PC2 sign: more left DN activity -> turn left (+)

    pcs = pcs / (Z @ pcs.T).std(0)[:, None]                         #scale so each action has std 1 before tanh

    C = pcs[[0, 2, 1]]                                              #rows: forward = PC1, sideways = PC3, turn = PC2
    W = np.zeros((3, X.shape[1]))
    W[:, alive] = C / sd[alive]                                     #fold the z-score into the weights (Hz -> action)
    b = -W @ mu                                                     #... & the mean into the bias

    #extra details saved in the json (for the report & checking the calibration)
    info = {"mean_hz": mu.tolist(),                                 #average rate of each DN (Hz)
            "std_hz": sd.tolist(),                                  #spread of each DN (Hz)
            "alive": alive.tolist(),                                #True = DN used, False = dead (weight 0)
            "explained_var": var[:5].tolist(),                      #share of DN variation in the top 5 PCs
            "corr_pc1_overall": float(np.corrcoef(Z @ pcs[0], overall)[0, 1]),          #how close forward (PC1) is to overall DN activity (1 = same)
            "corr_pc2_left_right": float(np.corrcoef(Z @ pcs[1], left_right)[0, 1])}    #how close turn (PC2) is to left - right DNs (1 = same)

    return W, b, info

def fit_matched(X_spike, X_rate, W_rate, b_rate):
    """Fit the spike decoder to give the same actions as the rate decoder on the same inputs.
    PCs have no fixed sign or order, so separate PCA decoders can disagree (rate & spike sideways had
    opposite signs -> a rate-trained policy crashed 100% on spike). Least squares on paired samples fixes that.

    Args:
        X_spike: spike DN rates (Hz), shape (samples, 32)
        X_rate: rate DN rates (Hz) for SAME random inputs, shape (samples, 32)
        W_rate, b_rate: rate decoder (from decoder_rate.json)

    Returns:
        W: spike decoder weights, shape (3, 32)
        b: spike decoder bias, shape (3,)
        info: dict with means, stds, alive DNs, match corr per action (saved for report)
    """
    Y = X_rate @ W_rate.T + b_rate                                  #target: rate decoder output before tanh, shape (samples, 3)
    mu, sd = X_spike.mean(0), X_spike.std(0)                        #mean & spread of each spike DN (saved, & used to find dead DNs)

    alive = sd > MIN_SD                                             #dead spike DNs get weight 0 (same rule as fit_decoder)
    A = np.c_[X_spike[:, alive], np.ones(len(X_spike))]             #live DN rates + a column of 1s (bias)
    C = np.linalg.lstsq(A, Y, rcond=None)[0]                        #least squares: A @ C ~ Y, shape (n_alive + 1, 3)

    W = np.zeros((3, X_spike.shape[1]))                             #one row per action, one column per DN (dead DNs = 0)
    W[:, alive] = C[:-1].T                                          #DN weights
    b = C[-1]                                                       #bias

    pred = X_spike @ W.T + b                                        #spike decoder output before tanh (same samples, to check the fit)

    info = {"mean_hz": mu.tolist(),                                 #average rate of each spike DN (Hz)
            "std_hz": sd.tolist(),                                  #spread of each spike DN (Hz)
            "alive": alive.tolist(),                                #True = DN used, False = dead (weight 0)
            "match_corr": [float(np.corrcoef(pred[:, i], Y[:, i])[0, 1]) for i in range(3)]}   #per action [fwd, side, turn]: 1 = spike gives the same action as rate
    
    return W, b, info

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="calibrate the fixed DN -> action decoder")
    parser.add_argument("--model", default="both", choices=["spike", "rate", "both"])
    parser.add_argument("--rounds", type=int, default=250)                  #decisions per brain (250 x 8 brains = 2000 samples)
    parser.add_argument("--match", action="store_true")                     #spike decoder fitted to copy decoder_rate.json (needs it first)
    parser.add_argument("--wiring", default="real", choices=["real", "shuffled"])   #which brain to calibrate
    args = parser.parse_args()

    folder = FOLDER if args.wiring == "real" else FOLDER.parent / "io_n2000_shuffled"   #real or random-wiring brain
    suffix = "" if args.wiring == "real" else f"_{args.wiring}"                         #shuffled -> decoder_rate_shuffled.json

    if args.match:
        start = time.time()
        with open(ROOT / "configs" / f"decoder_rate{suffix}.json") as f:
            dec_r = json.load(f)
        X_rate = collect("rate", args.rounds, folder=folder)                            #same seed -> same random inputs for both brains
        X_spike = collect("spike", args.rounds, folder=folder)
        W, b, info = fit_matched(X_spike, X_rate, np.array(dec_r["W"]), np.array(dec_r["b"]))
        out = ROOT / "configs" / f"decoder_spike{suffix}.json"
        with open(out, "w") as f:
            json.dump({"model": "spike",
                       "method": "least squares: spike DN rates -> rate decoder output (before tanh) on the same "
                                 "random 0-200 Hz inputs, then tanh",
                       "samples": len(X_spike), "W": W.tolist(), "b": b.tolist(), **info}, f, indent=2)
        print(f"spike (matched): {len(X_spike)} samples in {time.time() - start:.0f} s | alive DNs {sum(info['alive'])}/32 | "
              f"match corr [fwd, side, turn] {np.round(info['match_corr'], 2).tolist()} -> {out.name}")
        sys.exit()


    for model in (["spike", "rate"] if args.model == "both" else [args.model]):
        start = time.time()
        X = collect(model, args.rounds, folder=folder)
        W, b, info = fit_decoder(X)
        act = np.tanh(X @ W.T + b)                                          #decoded actions on the calibration data

        out = ROOT / "configs" / f"decoder_{model}{suffix}.json"
        with open(out, "w") as f:
            json.dump({"model": model,
                       "method": "z-score each DN, top 3 PCs of DN rates under random 0-200 Hz inputs; "
                                 "forward = PC1, sideways = PC3, turn = PC2, each scaled to std 1, then tanh",
                       "samples": len(X), "W": W.tolist(), "b": b.tolist(), **info}, f, indent=2)

        print(f"{model}: {len(X)} samples in {time.time() - start:.0f} s | DN mean {X.mean():.1f} Hz | "
              f"alive DNs {sum(info['alive'])}/32 | PC var {np.round(info['explained_var'][:3], 2).tolist()}")
        print(f"   PC1 vs overall {info['corr_pc1_overall']:.2f} | PC2 vs left-right {info['corr_pc2_left_right']:.2f} | "
              f"action mean {np.round(act.mean(0), 2).tolist()} | action std {np.round(act.std(0), 2).tolist()} -> {out.name}")