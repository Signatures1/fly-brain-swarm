"""
Rate-based version of the fly brain (same connectome & constants as lif_numpy.py).
Each neuron has a firing rate instead of spikes -> no randomness & a bigger time step,
so it is much faster for training. Same interface as FlyBrainLIF.

Model (per neuron):
    g = tau * sum(presynaptic rate * weight)          (average synaptic input)
    v = v_0 + g                                       (resting voltage with that input)
    target rate = 1 / (t_rfc + t_mbr * ln((v - v_rst) / (v - v_th)))   if v > v_th, else 0
    rate moves toward target rate with time constant tau
    input neurons: rate = the input rate (every poisson kick is a spike in the LIF model)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp

from lif_numpy import PARAMS            #same consts as spiking model

class FlyBrainRate:
    """Rate version of FlyBrainLIF (same interface: set_inputs, reset, run)."""

    def __init__(self, folder, n_brains=1, dt=1.0, params=PARAMS):
        """Load a subcircuit & set up n_brains copies.

        Args:
            folder: subcircuit folder (completeness.csv + connectivity.parquet)
            n_brains: how many brains to run at once (one per drone/env)
            dt: time step in ms (1 ms is fine since there are no spikes)
            params: LIF constants (mV, ms)
        """
        folder = Path(folder)
        comp = pd.read_csv(folder / "completeness.csv", index_col=0)        #neuron table
        con = pd.read_parquet(folder / "connectivity.parquet")              #connection table
        self.p, self.dt, self.B = params, dt, n_brains
        self.n = len(comp)                                      #num of neurons
        self.flyid2i = {f: i for i, f in enumerate(comp.index)} #FlyWire ID -> subcircuit index

        w = con["Excitatory x Connectivity"].to_numpy() * params["w_syn"]   #weight in mV (negative = inhibitory)
        self.W = sp.csr_matrix(                                 #W[pre, post] = weight
            (w, (con["Presynaptic_Index"].to_numpy(), con["Postsynaptic_Index"].to_numpy())),
            shape=(self.n, self.n)
        )

        self.WT = self.W.T.tocsr()                              #flipped (post, pre), faster for the update
        self.inputs = np.array([], dtype=int)
        self.reset()

    def set_inputs(self, flywire_ids):
        """Choose which neurons are inputs.

        Args:
            flywire_ids: FlyWire IDs of the input neurons
        """
        self.inputs = np.array([self.flyid2i[f] for f in flywire_ids])      #FlyWire IDs -> subcircuit indices (pos in rate arr)

    def reset(self):
        """Set every neurons rate back to 0."""
        self.r = np.zeros((self.B, self.n))         #rate per neuron in spikes per ms

    def target_rate(self, g):
        """Turn average synaptic input into a firing rate (LIF formula).

        Args:
            g: average synaptic input in mV, shape (n_brains, n_neurons)

        Returns:
            target rate in spikes per ms, same shape
        """
        p = self.p
        v = p["v_0"] + g                            #resting voltage with this input
        out = np.zeros_like(v)                      #rate 0 by default (neurons below -> silent)
        on = v > p["v_th"] + 1e-6                   #only neurons above fire (1e-6 => !dividing by ~0)
        #time per spike = refractory time + time to charge from v_rst up to v_th -> rate = 1 / time per spike
        out[on] = 1.0 / (p["t_rfc"] + p["t_mbr"] * np.log((v[on] - p["v_rst"]) / (v[on] - p["v_th"])))  
        return out

    def run(self, duration_ms, rates_hz):
        """Run all brains for duration_ms.

        Args:
            duration_ms: brain time to run ms
            rates_hz: input rate for every input neuron, shape (n_brains, n_inputs)

        Returns:
            expected spike count per neuron (rate x time), shape (n_brains, n_neurons)
        """
        p, dt = self.p, self.dt                             #consts & time step
        r_in = np.asarray(rates_hz, dtype=float) * 1e-3     #Hz -> spikes per ms
        a = dt / p["tau"]                                   #how far rates move toward target each step
        counts = np.zeros((self.B, self.n))                 #expected spikes per neuron

        for _ in range(int(round(duration_ms / dt))):       #one loop = one time step
            g = p["tau"] * (self.WT @ self.r.T).T           #average synaptic input to every neuron
            target = self.target_rate(g)                    #rate each neuron is heading toward

            if len(self.inputs):                            #skip if no inputs set yet
                target[:, self.inputs] = r_in               #input neurons follow input rate

            self.r += a * (target - self.r)                 #move rates toward target
            counts += self.r * dt                           #expected spikes this step

        return counts