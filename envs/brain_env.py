"""
Brain environment for fly-brain drones (Week 3 step 4b).
Wraps GoalEnv: the policy (encoder) picks 16 input rates per drone, the fixed fly brain runs
for one decision (~104 ms), a fixed decoder turns the 32 output DN rates into [forward, sideways, turn],
& GoalEnv flies that action. Same interface as GoalEnv, so mappo.py can train on it unchanged.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]      
sys.path.insert(0, str(ROOT / "scripts"))           #scripts/

from lif_numpy import FlyBrainLIF                           #spiking brain (evaluation)
from rate_brain import FlyBrainRate                         #rate brain (faster, training)
from envs.goal_env import GoalEnv, CTRL_HZ, DECISION_STEPS
from envs.goal_env import GoalEnv, CTRL_HZ, DECISION_STEPS, MSG_DIM

FOLDERS = {"real": ROOT / "data" / "subcircuits" / "io_n2000",                  #real FlyWire wiring (build_subcircuit.py)
           "shuffled": ROOT / "data" / "subcircuits" / "io_n2000_shuffled"}     #same neurons, connections sent to random targets (shuffle_wiring.py)
NEURONS = ROOT / "configs" / "neurons.json"                 #chosen inputs/outputs (select_neurons.py)
RATE_MAX = 200.0                                            #max input rate Hz (encoder action 1 -> 200 Hz, -1 -> 0 Hz)
DN_SCALE = 20.0                                             #DN rate (Hz) that gives a ~0.76 action after tanh (placeholder decoder)

class BrainEnv:
    """GoalEnv driven through the fly brain: encoder rates -> brain -> decoder -> drone action."""

    def __init__(self, n_drones=1, n_goals=1, episode_s=20, seed=0, decision_steps=DECISION_STEPS, model="spike", messages=False, drop_p=0.0, wiring="real"):
        """Create the GoalEnv, one brain per drone, & the decoder.

        Args:
            n_drones: num of drones
            n_goals: num of goals per episode
            episode_s: episode length s
            seed: random seed (layouts; brain noise uses seed + 2)
            decision_steps: control steps per decision (5 = ~104 ms of brain time)
            model: "spike" (FlyBrainLIF, dt 0.2) or "rate" (FlyBrainRate, dt 1)
            messages: True = encoder also outputs a 4-value message (skips the brain, goes to GoalEnv message channel)
            drop_p: chance each message is lost
            wiring: "real" (FlyWire) or "shuffled" (random-wiring control)
        """
        self.env = GoalEnv(n_drones=n_drones, n_goals=n_goals, episode_s=episode_s, seed=seed, decision_steps=decision_steps, messages=messages, drop_p=drop_p)     #drones + physics (+ message channel)
        self.N = n_drones
        self.decision_ms = 1000.0 * decision_steps / CTRL_HZ        #brain time per decision (5 / 48 s = ~104.2 ms)

        with open(NEURONS) as f:
            io = json.load(f)
        inputs = [i for g in io["inputs"].values() for i in g]      #16 input IDs (flat)
        outputs = io["outputs"]["left"] + io["outputs"]["right"]    #32 output DN IDs (16 left, then 16 right)

        if model == "spike":
            self.brain = FlyBrainLIF(FOLDERS[wiring], n_brains=n_drones, dt=0.2, seed=seed + 2)     #dt 0.2 matches Brian2 (r 0.995)
        else:
            self.brain = FlyBrainRate(FOLDERS[wiring], n_brains=n_drones, dt=1.0)                   #no spikes, bigger step
        self.brain.set_inputs(inputs)
        self.out_idx = np.array([self.brain.flyid2i[o] for o in outputs])                   #DNs as subcircuit indices

        self.n_in = len(inputs)                                     #16 encoder outputs per drone
        
        suffix = "" if wiring == "real" else f"_{wiring}"                       #shuffled brain has its own decoder
        dec_path = ROOT / "configs" / f"decoder_{model}{suffix}.json"           #calibrated decoder (calibrate_decoder.py)

        if wiring != "real" and not dec_path.exists():
            raise SystemExit(f"missing {dec_path.name}: run calibrate_decoder.py --wiring {wiring} first")
        
        if dec_path.exists():
            with open(dec_path) as f:
                dec = json.load(f)
            self.W, self.b = np.array(dec["W"]), np.array(dec["b"]) #fixed calibrated decoder
        else:
            self.W, self.b = self.default_decoder(len(outputs))     #placeholder until calibrated

        #same sizes as GoalEnv, except the action = encoder output
        self.obs_dim = self.env.obs_dim                             #20, or 25 with messages (actor sees the same obs)
        self.messages = messages
        self.act_dim = self.n_in + (MSG_DIM if messages else 0)     #16 input rates (+ 4 message values)
        self.state_dim = self.env.state_dim                         #critic sees the same global state
        self.decision_steps = decision_steps

    @staticmethod
    def default_decoder(n_out):
        """Placeholder decoder (used if configs/decoder_{model}.json is missing).

        forward= all DNs average, turn = left DNs average - right DNs average, sideways = 0.

        Args:
            n_out: num of output DNs (32: 16 left, 16 right)

        Returns:
            W: decoder weights, shape (3, n_out)
            b: decoder bias, shape (3,)
        """
        half = n_out // 2
        W = np.zeros((3, n_out))
        W[0, :] = 1.0 / n_out       #forward: mean of all DNs
        #Turn:
        W[2, :half] = 1.0 / half    #(+) left DNs mean
        W[2, half:] = -1.0 / half   #(-) right DNs mean (sign is a guess, calibration decides)
        return W / DN_SCALE, np.zeros(3)    #Hz -> action units

    @property
    def t(self):
        """Control steps so far (same GoalEnv.t)."""
        return self.env.t

    def global_state(self):
        """Global state for the critic (same GoalEnv)."""
        return self.env.global_state()

    def reset(self):
        """Start a new episode: new layout & every brain back to rest.

        Returns:
            observation of every drone, shape (n_drones, obs_dim)
        """
        self.brain.reset()
        return self.env.reset()

    def decode(self, dn_hz):
        """Turn DN firing rates into drone actions.

        Args:
            dn_hz: firing rate of each output DN, shape (n_drones, 32)

        Returns:
            actions, shape (n_drones, 3), each -1..1: [forward, sideways, turn]
        """
        return np.tanh(dn_hz @ self.W.T + self.b)                       #weighted sum per action -> squash to -1..1

    def step(self, enc_actions):
        """One decision: encoder rates -> brain (~104 ms) -> decoder -> GoalEnv.step.

        Args:
            enc_actions: encoder output per drone, shape (n_drones, 16), each -1..1

        Returns:
            obs, reward, done, info: same as GoalEnv.step(); info also has
            "dn_hz" (n_drones, 32) & "drone_action" (n_drones, 3)
        """
        a = np.clip(np.asarray(enc_actions, dtype=float), -1, 1)        #same clip as GoalEnv
        rates = (a[:, :self.n_in] + 1.0) / 2.0 * RATE_MAX               #first 16 -> 0..200 Hz brain inputs

        counts = self.brain.run(self.decision_ms, rates)                #spikes per neuron this decision, shape (n_drones, n)
        dn_hz = counts[:, self.out_idx] / (self.decision_ms / 1000.0)   #DN spikes -> Hz
        drone_action = self.decode(dn_hz)                               #DN rates -> [fwd, side, turn]

        env_action = np.hstack([drone_action, a[:, self.n_in:]]) if self.messages else drone_action   #+ 4 message values (skip brain)
        obs, reward, done, info = self.env.step(env_action)             #fly it for decision_steps control steps

        info["dn_hz"] = dn_hz
        info["drone_action"] = drone_action

        return obs, reward, done, info

if __name__ == "__main__":
    #small test: 1 drone, 1 goal, 5 s, random encoder actions, both brain models
    for model in ["spike", "rate"]:
        env = BrainEnv(n_drones=1, n_goals=1, episode_s=5, model=model)
        obs = env.reset()
        rng = np.random.default_rng(0)
        done, n, dn_sum, acts, start = False, 0, 0.0, [], time.time()
        while not done:
            obs, reward, done, info = env.step(rng.uniform(-1, 1, size=(1, env.act_dim)))     #random encoder output
            n += 1
            dn_sum += info["dn_hz"].mean()
            acts.append(info["drone_action"][0])
        acts = np.array(acts)
        print(f"{model:>5}: {n} decisions | obs {obs.shape} | act_dim {env.act_dim} | DN mean {dn_sum / n:5.1f} Hz | "
              f"fwd {acts[:, 0].min():.2f}..{acts[:, 0].max():.2f} | turn {acts[:, 2].min():.2f}..{acts[:, 2].max():.2f} | "
              f"{1000 * (time.time() - start) / n:.0f} ms per decision | {info['crash_type']}")