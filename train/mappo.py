"""
MAPPO training for the goal-collection environment (Week 2, updated Week 3, baseline B1).
Shared actor (parameter sharing) + centralized critic on the global state (CTDE).
One step = one decision (the env holds each action for decision_steps control steps).
Loop: collect experience -> compute advantages -> PPO update -> repeat.
"""
import numpy as np
import torch     
import torch.nn as nn
import argparse
import time
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

from envs.goal_env import GoalEnv, DECISION_STEPS
from envs.brain_env import BrainEnv
from train.networks import Actor, Critic

def collect(env, actor, critic, obs, n_steps, ippo=False):
    """Fly the drones with the current actor for n_steps and record everything.

    Args:
        env: the Goal enviroment
        actor: shared policy network
        critic: centralized value network
        obs: current observation of every drone, shape (n_drones, obs_dim)
        n_steps: how many decisions to collect

    Returns:
        data: dict of tensors, one entry per decision:
              obs (n_steps, n_drones, obs_dim), state (n_steps, state_dim), act (n_steps, n_drones, act_dim),
              logp (n_steps, n_drones), val (n_steps,), rew (n_steps,), done (n_steps,)
        obs: observation to continue from next time
        stats: dict with lists of finished episodes returns, goals, and crashes
    """
    buf = {"obs": [], "state": [], "act": [], "logp": [], "val": [], "rew": [], "done": []}  #one list per item, filled each step
    stats = {"returns": [], "goals": [], "crashes": []}                         #results of each FINISHED episode
    ep_return = 0.0                                                             #current running team reward

    for _ in range(n_steps):
        o = torch.as_tensor(obs, dtype=torch.float32)       #numpy -> torch
        s = o if ippo else torch.as_tensor(env.global_state(), dtype=torch.float32)    #critic input: own obs (IPPO) or global state (MAPPO)

        with torch.no_grad():                               #running and saving, no learning
            d = actor.dist(o)                               #each drones action distribution (average + randomness)
            act = d.sample()                                #pick an action: random sample from it = exploration
            logp = d.log_prob(act).sum(-1)                  #likelyhood of action (per drone) (PPO)
            val = critic(s)                                 #critics prediction of future team reward

        next_obs, rew, done, info = env.step(act.numpy())   #enviroment clips actions between: -1,...,1

        #save for later learning
        buf["obs"].append(o)
        buf["state"].append(s)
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

    data = {k: torch.stack(buf[k]) for k in ["obs", "state", "act", "logp", "val"]}  #list of tensors -> one tensor
    data["rew"] = torch.tensor(buf["rew"], dtype=torch.float32)             #rewards are plain num -> one tensor
    data["done"] = torch.tensor(buf["done"], dtype=torch.float32)           #1.0 = episode ended at this step
    return data, obs, stats

def compute_gae(data, last_val, gamma=0.99, lam=0.95):
    """Score every step: was the previous action better or worse that expected critic?

    Args:
        data: dict from collect() (useses rew, val, done)
        last_val: critics value of the global state AFTER the last collected step
        gamma: how much future rewards count (0.99 = slightly less than now); per decision -> ~10 s horizon at ~9.6 decisions/s (was ~2 s at 48 Hz), re-check on 1d1g
        lam: how far ahead to blend the scores (0.95 = smooth, looks many steps ahead)
    
    Returns:
        adv: advantage step per step, shape (n_steps,): (+) = better than expected, (-) = worse
        ret: target value per step for training the critic, shape (n_steps,)
    """
    rew, val, done = data["rew"], data["val"], data["done"]
    n = len(rew)
    adv = torch.zeros_like(val)     #(n_steps,) for MAPPO, (n_steps, n_drones) for IPPO (one value per drone)
    gae = 0.0               #running blended score (built backwards)

    for t in reversed(range(n)):                                #go from the last step back to the first
        next_val = last_val if t == n - 1 else val[t + 1]       #critics value of the next moment
        alive = 1.0 - done[t]                                   #0 if the episode ended here (no next moment)
        surprise = rew[t] + gamma * next_val * alive - val[t]   #one-step "better or worse than expected"
        gae = surprise + gamma * lam * alive * gae              #blend with the (already computed) later steps
        adv[t] = gae

    ret = adv + val         #what the value SHOULD have been (critics target)
    return adv, ret

def ppo_update(actor, critic, opt, data, adv, ret, epochs=10, minibatch=256, clip=0.2, vf_coef=0.5, ent_coef=0.0, max_grad=0.5, target_kl=0.02):
    """Nudge the actor toward better-than-expected actions and the critic toward real returns.

    Args:
        actor, critic: the networks being trained
        opt: optimizer for both networks (Adam)
        data: dict from collect() (uses obs, state, act, logp)
        adv: advantage per step from compute_gae(), shape (n_steps,)
        ret: target value per step from compute_gae(), shape (n_steps,)
        epochs: passes over the batch
        minibatch: steps per gradient update
        clip: max change in action probability per batch (0.2 = +-20%)
        vf_coef: weight of the critics loss
        ent_coef: weight of the "stay random" bonus (0 = off; 0.01 made the noise grow instead of shrink)
        max_grad: cap on gradient size (stability)
        target_kl: stop this batchs updates early if the actor moves more than ~this much (stability)
    
    Return:
        dict with the last policy loss, value loss, entropy, and kl (for logging)
    """
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)                   #normalize: mean 0, spread 1
    params = list(actor.parameters()) + list(critic.parameters())   #every learnable weight in both networks
    n = len(adv)                                                    #num of collected decisions in this batch (ex: 1024)

    stop = False                                                    #set True when the actor has moved far enough this batch
    for _ in range(epochs):
        order = torch.randperm(n)                                   #shuffle steps each pass
        for start in range(0, n, minibatch):
            b = order[start:start + minibatch]                      #indices of this chunk
            obs = data["obs"][b]                                    #(chunk, n_drones, obs_dim)

            d = actor.dist(obs)                                     #actors current opinion
            logp = d.log_prob(data["act"][b]).sum(-1)               #new likelihood for old actions; per drone
            ratio = torch.exp(logp - data["logp"][b])               #new / old likelihood (1 = unchanged)
            a = adv[b] if adv.dim() == 2 else adv[b].unsqueeze(-1)  #IPPO: own advantage per drone; MAPPO: same team advantage for all drones

            unclipped = ratio * a                                   #normal policy-gradient push
            clipped = torch.clamp(ratio, 1 - clip, 1 + clip) * a    #same push (capped at +-20% change)
            policy_loss = -torch.min(unclipped, clipped).mean()     #PPO: take the more careful of the two

            value_loss = ((critic(data["state"][b]) - ret[b]) ** 2).mean()  #critic (predict the real returns from the global state)
            entropy = d.entropy().sum(-1).mean()                    #how random the actor still is

            loss = policy_loss + vf_coef * value_loss - ent_coef * entropy      #one combined loss

            kl = (data["logp"][b] - logp).mean().item()             #how far the actor moved from the one that collected this data
            if kl > 1.5 * target_kl:                                #moved too far already -> stop updating on this batch
                stop = True
                break

            opt.zero_grad()                                         #clear old gradients
            loss.backward()                                         #work out how to change every weight
            nn.utils.clip_grad_norm_(params, max_grad)              #cap the size of the change
            opt.step()                                              #apply the change
        if stop:
            break                                                   #skip the remaining epochs too

    return {"policy_loss": policy_loss.item(), "value_loss": value_loss.item(), "entropy": entropy.item(), "kl": kl}

def train(drones=1, goals=1, seconds=5, iters=50, steps=1024, lr=1e-4, seed=0, run="test", save_every=10, decision_steps=DECISION_STEPS, brain=None, messages=False, ippo=False, wiring="real"):
    """Train MAPPO: repeat collect -> score -> update, with logging & checkpoints.

    Args:
        drones, goals, seconds: enviroment setup (start small)
        iters: how many collect/update rounds
        steps: decisions collected per round (1024 decisions = 5120 control steps)
        lr: learning rate (how big each update step is)
        seed: random seed (same seed = same run)
        run: name of THIS run (folder under results/mappo/)
        save_every: checkpoint every THIS many rounds
        decision_steps: control steps each action is held for (5 = ~9.6 decisions per s)
        brain: None = B1 (actor -> drone actions), "spike" or "rate" = actor is the encoder of the fly brain
        messages: True = drones send each other 4 nums every decision
        ippo: True = each drones critic sees only its own obs (IPPO); False = centralized critic on global state (MAPPO)
        wiring: "real" or "shuffled" brain (random-wiring control)
    """
    np.random.seed(seed)
    torch.manual_seed(seed)                     #same seed -> same network start + same sampling

    out = Path("results") / "mappo" / run       #folder for this run (ex: results/mappo/1d1g_s0)
    out.mkdir(parents=True, exist_ok=True)      #create it if doesnt exist; fine if it exists
    writer = SummaryWriter(out)                 #TensorBoard logger: writes learning curves into that folder

    if brain:                                                                           #actor = encoder (16 input rates) -> brain -> decoder
        env = BrainEnv(n_drones=drones, n_goals=goals, episode_s=seconds, seed=seed, decision_steps=decision_steps, model=brain, messages=messages, wiring=wiring)
    else:                                                                               #B1: actor -> drone actions directly
        env = GoalEnv(n_drones=drones, n_goals=goals, episode_s=seconds, seed=seed, decision_steps=decision_steps, messages=messages)

    actor, critic = Actor(env.obs_dim, env.act_dim), Critic(env.obs_dim if ippo else env.state_dim)     #IPPO critic: own obs; MAPPO critic: global state
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=lr) #Adam: tool that applies weight changes; lr = step size

    obs = env.reset()                                       #start the first episode
    recent = {"returns": [], "goals": [], "crashes": []}    #last 20 finished episodes (smoother numbers than 1 episode)
    start = time.time()                                     #timer for the whole run

    for it in range(1, iters + 1):                          #one iteration = collect -> score -> update -> log
        frac = 1.0 - (it - 1) / iters                       #1.0 at the start -> ~0 at the end
        for g in opt.param_groups:
            g["lr"] = lr * frac                             #shrink the update size as training goes on (stops late drops)

        #1. collect: fly with the current actor and record everything
        data, obs, stats = collect(env, actor, critic, obs, steps, ippo)    #observation is kept so the next round continues mid-episode
        for k in recent:
            recent[k] = (recent[k] + stats[k])[-20:]                        #add newly finished episodes, keep only the latest 20

        #2. score: which actions were better/worse than expected
        with torch.no_grad():                                               #predicting, not learning
            critic_in = obs if ippo else env.global_state()                 #same input the critic used in collect()
            last_val = critic(torch.as_tensor(critic_in, dtype=torch.float32))  #value of where collecting stopped
        adv, ret = compute_gae(data, last_val)                              #advantages (actor) + target values (critic)

        #3. update: nudge actor + critic using this batch
        losses = ppo_update(actor, critic, opt, data, adv, ret)             #returns the losses for logging

        #4. log: print progress + save curves for TensorBoard
        if recent["returns"]:                                                #only if at least one episode has finished
            avg_ret = float(np.mean(recent["returns"]))                      #average team reward per episode
            avg_goals = float(np.mean(recent["goals"]))                      #average goals collected per episode
            success = float(np.mean([g == goals for g in recent["goals"]]))  #fraction of episodes that collected all goals
            crash = float(np.mean(recent["crashes"]))                        #fraction of episodes that ended in a crash
            writer.add_scalar("episode/return", avg_ret, it)                 #one point on each curve per iteration
            writer.add_scalar("episode/goals", avg_goals, it)
            writer.add_scalar("episode/success_rate", success, it)
            writer.add_scalar("episode/crash_rate", crash, it)
            print(f"iter {it:4d} | return {avg_ret:7.2f} | goals {avg_goals:.2f} | success {success:4.0%} "
                  f"| crash {crash:4.0%} | {time.time() - start:5.0f} s")   #one progress line in the terminal
        for k, v in losses.items():
            writer.add_scalar(f"loss/{k}", v, it)                                       #policy loss, value loss, entropy curves
        writer.add_scalar("loss/action_std", actor.log_std.exp().mean().item(), it)     #exploration level (slowly drops as it learns)
        writer.add_scalar("loss/lr", opt.param_groups[0]["lr"], it)                     #current learning rate (shrinks over training)

        #5. checkpoint: save the networks so progress isn't lost
        if it % save_every == 0 or it == iters:                             #every save_every rounds, and always at end
            torch.save({"actor": actor.state_dict(),                        #actor weights (evaluate.py loads)
                        "critic": critic.state_dict(),                      #critic weights (resume training)
                        "opt": opt.state_dict(),                            #optimizer memory (resume training)
                        "iter": it,                                         #which round it is
                        "config": {"drones": drones, "goals": goals, "seconds": seconds, "seed": seed,      #setup used
                                   "obs_dim": env.obs_dim, "act_dim": env.act_dim,                          #network sizes (evaluate.py rebuilds the actor)
                                   "state_dim": env.state_dim, "decision_steps": decision_steps,
                                   "brain": brain, "messages": messages, "ippo": ippo, "wiring": wiring}},  #None = B1, "spike"/"rate" = brain run; messages on/off
                       out / f"ckpt_{it:04d}.pt")                           #(ex: ckpt_0050.pt) (4 digits so files sort in order)

    writer.close()                                                          #finish writing the TensorBoard log
    print(f"done: {iters} iters in {time.time() - start:.0f} s -> {out}")   #total time + where results are

def self_test():
    """Quick check of parts 2-4a on an untrained actor (no full training).
    Tests: collect() shapes, compute_gae() shapes + advantage stats,
    and that one ppo_update() runs without NaN and actually changes the actor.
    Run with: python -m train.mappo --self_test
    """

    #small test: collect 512 decisions with an untrained actor (1 drone, 1 goal, 5 s episodes), then score them
    env = GoalEnv(n_drones=1, n_goals=1, episode_s=5)
    actor, critic = Actor(env.obs_dim, env.act_dim), Critic(env.state_dim)
    obs = env.reset()

    #part 2: collect
    data, obs, stats = collect(env, actor, critic, obs, n_steps=512)
    for k, v in data.items():
        print(f"{k:5s} {tuple(v.shape)}")                                    #shape of everything collected
    print("episodes finished:", len(stats["returns"]), "| returns:", np.round(stats["returns"], 2))

    #part 3: score
    with torch.no_grad():
        last_val = critic(torch.as_tensor(env.global_state(), dtype=torch.float32))     #value of where collecting stopped
    adv, ret = compute_gae(data, last_val)
    print("adv shape:", tuple(adv.shape), "| ret shape:", tuple(ret.shape))
    print(f"adv mean {adv.mean():.2f}, std {adv.std():.2f} | biggest {adv.max():.2f}, smallest {adv.min():.2f}")

    #part 4a: one PPO update
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=3e-4)
    before = actor.log_std.detach().clone()
    losses = ppo_update(actor, critic, opt, data, adv, ret)
    print("losses:", {k: round(v, 3) for k, v in losses.items()})
    print("actor changed:", not torch.equal(before, actor.log_std.detach()))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="train MAPPO + MLP (baseline B1)")
    parser.add_argument("--self_test", action="store_true")                         #run the quick parts 2-4a check instead of training
    parser.add_argument("--drones", type=int, default=1)
    parser.add_argument("--goals", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=5)                         #episode length (short for early tests)
    parser.add_argument("--iters", type=int, default=50)                            #collect/update rounds
    parser.add_argument("--steps", type=int, default=1024)                          #decisions collected per round (bigger = steadier updates)
    parser.add_argument("--lr", type=float, default=1e-4)                           #learning rate (smaller = more stable)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run", type=str, default="test")                          #results/mappo/<run>/
    parser.add_argument("--messages", action="store_true")                          #turn on the 4-num message channel
    parser.add_argument("--save_every", type=int, default=10)                       #checkpoint frequency
    parser.add_argument("--decision_steps", type=int, default=DECISION_STEPS)       #control steps per decision (5 = ~9.6 Hz)
    parser.add_argument("--brain", choices=["spike", "rate"], default=None)         #None = B1 MLP; spike/rate = fly brain
    parser.add_argument("--ippo", action="store_true")                              #critic sees own obs only (coach check)
    parser.add_argument("--wiring", choices=["real", "shuffled"], default="real")   #brain wiring: real FlyWire or shuffled control
    args = parser.parse_args()

    if args.self_test:
        self_test()                                                                 #quick sanity check
    else:
        train(**{k: v for k, v in vars(args).items() if k != "self_test"})          #real training (every option except --self_test)