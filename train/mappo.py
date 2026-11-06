"""
MAPPO training for the goal-collection environment (Week 2, baseline B1).
Shared actor (parameter sharing) + centralized critic (CTDE).
Loop: collect experience -> compute advantages -> PPO update -> repeat.
"""
import numpy as np
import torch     

from envs.goal_env import GoalEnv
from train.networks import Actor, Critic

def collect(env, actor, critic, obs, n_steps):
    """Fly the drones with the current actor for n_steps and record everything.

    Args:
        env: the Goal enviroment
        actor: shared policy network
        critic: centralized value network
        obs: current observation of every drone, shape (n_drones, 18)
        n_steps: how many control steps to collect

    Returns:
        data: dict of tensors, one entry per step:
              obs (n_steps, n_drones, 18), act (n_steps, n_drones, 4), logp (n_steps, n_drones),
              val (n_steps,), rew (n_steps,), done (n_steps,)
        obs: observation to continue from next time
        stats: dict with lists of finished episodes' returns, goals, and crashes
    """
    buf = {"obs": [], "act": [], "logp": [], "val": [], "rew": [], "done": []}  #one list per item, filled each step
    stats = {"returns": [], "goals": [], "crashes": []}                         #results of each FINISHED episode
    ep_return = 0.0                                                             #current running team reward

    for _ in range(n_steps):
        o = torch.as_tensor(obs, dtype=torch.float32)       #numpy -> torch

        with torch.no_grad():                               #running and saving, no learning
            d = actor.dist(o)                               #each drones action distribution (average + randomness)
            act = d.sample()                                #pick an action: random sample from it = exploration
            logp = d.log_prob(act).sum(-1)                  #likelyhood of action (per drone) (PPO)
            val = critic(o)                                 #critics prediction of future team reward

        next_obs, rew, done, info = env.step(act.numpy())   #enviroment clips actions between: -1,...,1

        #save for later learning
        buf["obs"].append(o)
        buf["act"].append(act)
        buf["logp"].append(logp)
        buf["val"].append(val)
        buf["rew"].append(rew)
        buf["done"].append(done)

        ep_return += rew
        if done:                #episode over: log it & start a new one
            stats["returns"].append(ep_return)
            stats["goals"].append(info["goals"])
            stats["crashes"].append(info["crashed"])
            ep_return = 0.0
            next_obs = env.reset()
        obs = next_obs

    data = {k: torch.stack(buf[k]) for k in ["obs", "act", "logp", "val"]}  #list of tensors -> one tensor
    data["rew"] = torch.tensor(buf["rew"], dtype=torch.float32)             #rewards are plain numbers -> one tensor
    data["done"] = torch.tensor(buf["done"], dtype=torch.float32)           #1.0 = episode ended at this step
    return data, obs, stats

def compute_gae(data, last_val, gamma=0.99, lam=0.95):
    """Score every step: was the previous action better or worse that expected critic?

    Args:
        data: dict from collect() (useses rew, val, done)
        last_val: critics value of observation AFTER the last collected step
        gamma: how much feature rewards count (0.99 = slightly less than now)
        lam: how far ahead to blend the scores (0.95 = smooth, looks many steps ahead)
    
    Returns:
        adv: advantage step per step, shape (n_steps,): (+) = better than expected, (-) = worse
        ret: target value per step for training the critic, shape (n_steps,)
    """
    rew, val, done = data["rew"], data["val"], data["done"]
    n = len(rew)
    adv = torch.zeros(n)
    gae = 0.0               #running blended score (built backwards)

    for t in reversed(range(n)):                                #go from the last step back to the first
        next_val = last_val if t == n - 1 else val[t + 1]       #critics value of the next moment
        alive = 1.0 - done[t]                                   #0 if the episode ended here (no next moment)
        surprise = rew[t] + gamma * next_val * alive - val[t]   #one-step "better or worse than expected"
        gae = surprise + gamma * lam * alive * gae              #blend with the (already computed) later steps
        adv[t] = gae

    ret = adv + val         #what the value SHOULD have been (critics target)
    return adv, ret

if __name__ == "__main__":
    #small test: collect 512 steps with an untrained actor (1 drone, 1 goal, 5 s episodes), then score them
    env = GoalEnv(n_drones=1, n_goals=1, episode_s=5)
    actor, critic = Actor(), Critic(n_drones=1)
    obs = env.reset()

    #part 2: collect
    data, obs, stats = collect(env, actor, critic, obs, n_steps=512)
    for k, v in data.items():
        print(f"{k:5s} {tuple(v.shape)}")                                    #shape of everything collected
    print("episodes finished:", len(stats["returns"]), "| returns:", np.round(stats["returns"], 2))

    #part 3: score
    with torch.no_grad():
        last_val = critic(torch.as_tensor(obs, dtype=torch.float32))        #value of where collecting stopped
    adv, ret = compute_gae(data, last_val)
    print("adv shape:", tuple(adv.shape), "| ret shape:", tuple(ret.shape))
    print(f"adv mean {adv.mean():.2f}, std {adv.std():.2f} | biggest {adv.max():.2f}, smallest {adv.min():.2f}")