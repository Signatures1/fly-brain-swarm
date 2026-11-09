"""
Fast NumPy version of the Shiu et al. fly-brain LIF model (Week 1, used again in Week 3).
Brian2 is too slow when paused every control step (1/48 s), so this runs the
same equations & constants as model.py, & can run one brain per drone at once.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

#same nums as model.py default_params (mV & ms)
PARAMS = {
    "v_0": -52.0,       #resting voltage (where v drifts back to)
    "v_rst": -52.0,     #voltage right after a spike
    "v_th": -45.0,      #spike when v goes above this
    "t_mbr": 20.0,      #how slowly v leaks back to rest (ms)
    "tau": 5.0,         #how fast a kick (g) fades (ms)
    "t_rfc": 2.2,       #rest time after a spike, neuron can't change (ms)
    "t_dly": 1.8,       #delay before a spike reaches the next neuron (ms)
    "w_syn": 0.275,     #voltage kick per synapse (mV)
    "f_poi": 250.0,     #how much bigger an input kick is vs a normal synapse
}

class FlyBrainLIF:
    """One or more copies of the same small fly brain (one per drone)"""

    def __init__(self, folder, n_brains=1, dt=0.1, params=PARAMS, seed=0):
        """Load a subcircuit & build the weight matrix.

        Args:
            folder: subcircuit folder (has completeness.csv & connectivity.parquet)
            n_brains: how many copies of the brain to run at once (1 per drone)
            dt: time step in ms (0.1 = Brian2's default)
            params: model constants (defaults to PARAMS, same as model.py)
            seed: random seed for the Poisson inputs (same seed = same run)
        """
        folder = Path(folder)           
        comp = pd.read_csv(folder / "completeness.csv", index_col=0)            #small neuron table
        con = pd.read_parquet(folder / "connectivity.parquet")                  #small connection table

        self.p = params                                                         #model constants
        self.dt = dt                                                            #time step (ms), same as Brian2's default (dt 0.1)
        self.B = n_brains                                                       #num of brains (1 per drone)
        self.n = len(comp)                                                      #num of neurons per brain
        self.flyid2i = {f: i for i, f in enumerate(comp.index)}                 #FlyWire ID -> small-brain index

        w = con["Excitatory x Connectivity"].to_numpy() * params["w_syn"]       #kick size per connection (mV), negative = inhibitory
        pre = con["Presynaptic_Index"].to_numpy()                               #"from" neuron
        post = con["Postsynaptic_Index"].to_numpy()                             #"to" neuron
        self.W = sp.csr_matrix((w, (pre, post)), shape=(self.n, self.n))        #W[a, b] = how hard neuron a kicks neuron b

        self.D = int(round(params["t_dly"] / dt))                               #delay in time steps (1.8 / 0.1 = 18) (dt 0.1)
        self.rng = np.random.default_rng(seed)                                  #random nums for Poisson inputs
        self.inputs = np.array([], dtype=int)                                   #input neurons
        self.reset()                                                           #start at rest

    def set_inputs(self, flywire_ids):
        """Choose which neurons get outside input (the encoder will drive these).

        Args:
            flywire_ids: list of FlyWire IDs of the input neurons
        """
        self.inputs = np.array([self.flyid2i[f] for f in flywire_ids])          #FlyWire IDs -> small-brain indices

    def reset(self):
        """Put every brain back to rest (call at the start of each episode).

        Sets v to rest, clears g, refractory timers, & the delay buffer.
        """
        B, n = self.B, self.n
        self.v = np.full((B, n), self.p["v_0"])                                 #all voltages at rest
        self.g = np.zeros((B, n))                                               #no kicks yet
        self.rfc = np.zeros((B, n))                                             #nobody is resting after a spike
        self.buf = np.zeros((self.D, B, n))                                     #18 slots holding kicks that haven't arrived yet (1.8 ms delay) (dt 0.1)
        self.k = 0                                                              #step counter (picks which buf slot to use)

    def run(self, duration_ms, rates_hz):
        """Run every brain forward in time (e.g. one control step = 1000/48 ms).

        Args:
            duration_ms: how long to run, in ms
            rates_hz: input rate (Hz) for each input neuron, shape (n_brains, n_inputs)

        Returns:
            spike count of every neuron during this run, shape (n_brains, n_neurons)
        """
        p, dt = self.p, self.dt
        kick = p["w_syn"] * p["f_poi"]                                          #size of one input kick (mV)
        prob = np.asarray(rates_hz, dtype=float) * dt / 1000                    #chance of input kick per step
        counts = np.zeros((self.B, self.n), dtype=np.int32)                     #spike counter

        for _ in range(int(round(duration_ms / dt))):                           #one loop = 0.1 ms (dt 0.1)
            #1. delayed input arrives: kicks sent D steps ago (18 at dt 0.1) are added to g
            slot = self.k % self.D                                              #buffer slot for this step (cycles 0..D-1)
            self.g += self.buf[slot]
            self.buf[slot] = 0.0                                                #clear the slot so it can hold new kicks

            #2. leak: v drifts to rest (+ g), g fades; resting neurons don't change
            awake = self.rfc <= 0
            dv = dt * (p["v_0"] - self.v + self.g) / p["t_mbr"]
            dg = -dt * self.g / p["tau"]
            self.v += np.where(awake, dv, 0.0)
            self.g += np.where(awake, dg, 0.0)

            #3. inputs: random kicks to the input neurons
            if len(self.inputs):
                hits = self.rng.random(prob.shape) < prob                       #True = this input gets a kick now
                self.v[:, self.inputs] += hits * kick

            #4. spikes
            self.rfc -= dt                                                      #rest time counts down
            spk = self.v > p["v_th"]                                            #who crossed the threshold
            if spk.any():
                self.v[spk] = p["v_rst"]                                        #reset voltage
                self.g[spk] = 0.0                                               #clear kicks
                self.rfc[spk] = p["t_rfc"]                                      #start resting
                self.rfc[:, self.inputs] = np.minimum(self.rfc[:, self.inputs], 0)      #inputs never rest (same as model.py)
                counts += spk

                #5. send kicks: spikes x W = input for other neurons, stored in this slot (read again in D steps = 1.8 ms)
                self.buf[slot] += (sp.csr_matrix(spk.astype(float)) @ self.W).toarray()
            self.k += 1
        return counts

if __name__ == "__main__":
    #quick self-test (week 1 sugar inputs on n1000, 630 data): run 2 brains for 100 ms, check they spike
    import sys
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "scripts"))
    from build_subcircuit import SEEDS_SUGAR

    brain = FlyBrainLIF(ROOT / "data" / "subcircuits" / "n1000", n_brains=2)
    brain.set_inputs(SEEDS_SUGAR)
    print("neurons:", brain.n, "| connections:", brain.W.nnz, "| delay steps:", brain.D)

    rates = np.full((2, len(brain.inputs)), 150.0)                          #both brains, all inputs at 150 Hz
    counts = brain.run(100, rates)                                          #run 100 ms
    print("spikes per brain:", counts.sum(axis=1))
    print("neurons that spiked:", (counts > 0).sum(axis=1))