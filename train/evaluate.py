"""
Shared evaluation for every controller (Week 2, updated Week 3).
Runs a policy on the same fixed set of layouts & reports the same metrics,
so B1 (MAPPO + MLP), B2 (PID + rule), & later the fly brain are evaluated fairly.
"""

import argparse
from collections import Counter

import numpy as np
import torch

from envs.goal_env import GoalEnv, CTRL_HZ, DECISION_STEPS
from envs.brain_env import BrainEnv
from baselines.pid_rule import rule_policy
from train.networks import Actor

#1000 so every policy is tested on the SAME layouts it has never seen
EVAL_SEED = 1000            #layout seed for testing: never used in training (training uses 0, 1, 2, ...)

def evaluate(policy, drones, goals, seconds, episodes=100, seed=EVAL_SEED, decision_steps=DECISION_STEPS, brain=None, messages=False, drop_p=0.0, wiring="real"):
    """Run a policy for many episodes & average the results.

    Args:
        policy: function (obs, ctrl_step_num) -> actions, shape (n_drones, act_dim)
        drones, goals, seconds: environment setup
        episodes: num of episodes to average over
        seed: layout seed (same seed = same layout for all policies)
        decision_steps: control steps each action is held for (same as training)
        brain: None = GoalEnv, "spike"/"rate" = BrainEnv (policy outputs encoder rates)

    Returns:
        dict: success rate, goals per episode, crash rate, avg time s, avg return
    """
    if brain:
        env = BrainEnv(n_drones=drones, n_goals=goals, episode_s=seconds, seed=seed, decision_steps=decision_steps, model=brain, messages=messages, drop_p=drop_p, wiring=wiring)    #brain run (same layouts)
    else:
        env = GoalEnv(n_drones=drones, n_goals=goals, episode_s=seconds, seed=seed, decision_steps=decision_steps, messages=messages, drop_p=drop_p)    #environment setup (same seed; same 100 layouts)
    
    success, got, crashes, times, returns, types = [], [], [], [], [], []           #one entry per episode

    for _ in range(episodes):                           #play one full episode per loop
        obs = env.reset()                               #new layout (next one in the fixed sequence)
        done, total = False, 0.0                        #not finished, no reward yet

        while not done:                                                             #while not finished
            obs, reward, done, info = env.step(policy(obs, env.t))                  #policy picks every drones action (env.t = control steps, for rules scan), sim moves 1 decision
            total += reward                                                         #add up the team reward

        #episode over: record how it went
        success.append(info["goals"] == goals)          #True if all goals collected
        got.append(info["goals"])                       #num of goals collected
        crashes.append(info["crashed"])                 #True if crashed
        times.append(env.t / CTRL_HZ)                   #episode length: control steps (env.t) / 48 = seconds
        returns.append(total)                           #total team reward this episode
        types.append(info["crash_type"])                #"wall", "floor", "drone", "none"

    #average every metric over all episodes (True/False averages -> rates, e.g. 0.42 = 42%)
    return {"success": np.mean(success), 
            "goals": np.mean(got), 
            "crash": np.mean(crashes), 
            "time": np.mean(times), 
            "return": np.mean(returns),
            "crash_types": dict(Counter(types))         #how many episodes ended each way
        }

def mappo_policy(ckpt_path):
    """Load a trained MAPPO actor from a checkpoint & wrap it as a policy.

    Args:
        ckpt_path: path to a ckpt_XXXX.pt file saved by train()
    
    Returns:
        policy: function (obs, ctrl_step_num) -> actions (average action, no exploration noise)
        config: the drones/goals/seconds/seed + network sizes it was trained with
    """
    ckpt = torch.load(ckpt_path)                #the saved dict from train() (actor, critic, ...)
    cfg = ckpt["config"]
    if "obs_dim" not in cfg:                    #week 2 checkpoints: old obs (18) & actions (4)
        raise SystemExit("old week 2 checkpoint (18 obs, 4 actions): evaluate it with commit c70ddd3")
    actor = Actor(cfg["obs_dim"], cfg["act_dim"])   #empty actor with random weights, same size as training
    actor.load_state_dict(ckpt["actor"])        #replace random with the trained weights
    actor.eval()                                #testing mode

    #inner function: remembers current actor, & matches rule_policys inputs -> evaluate() can use either
    def policy(obs, ctrl_step_num):                                         #ctrl_step_num isn't used by MAPPO (only rule needs)
        with torch.no_grad():                                               #just running (not learning)
            o = torch.as_tensor(obs, dtype=torch.float32)                   #numpy -> torch
            return actor.dist(o).mean.numpy()                               #average action (no random noise) -> numpy for the environment
    
    return policy, cfg

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="evaluate a controller on fixed layouts")
    parser.add_argument("--policy", choices=["rule", "mappo"], required=True)   #which controller to test (must be given)
    parser.add_argument("--ckpt", type=str, default=None)                       #MAPPO checkpoint file (only for --policy mappo)
    parser.add_argument("--drones", type=int, default=None)                     #None = use training setup (MAPPO) or 1 (rule)
    parser.add_argument("--goals", type=int, default=None)                      #same as above
    parser.add_argument("--seconds", type=float, default=20)                    #episode length (keep the same for every policy)
    parser.add_argument("--episodes", type=int, default=100)                    #episodes to average over
    parser.add_argument("--seed", type=int, default=EVAL_SEED)                  #layout seed (1000 = official; another seed to confirm a checkpoint choice)
    parser.add_argument("--brain", choices=["spike", "rate"], default=None)     #brain checkpoints: model to evaluate with (default = trained with)
    parser.add_argument("--drop_p", type=float, default=0.0)                    #chance each message is lost (0 = all arrive)
    args = parser.parse_args()

    if args.policy == "mappo":
        policy, cfg = mappo_policy(args.ckpt)                               #load the trained actor
        drones = args.drones or cfg["drones"]                               #"or": use the typed value, else the training setup
        goals = args.goals or cfg["goals"]
        decision_steps = cfg["decision_steps"]                              #same decision rate as training
        brain = args.brain or cfg.get("brain")                              #brain run: train on rate -> evaluate on spike
        messages = cfg.get("messages", False)                               #old checkpoints = no messages
        wiring = cfg.get("wiring", "real")                                  #old checkpoints = real wiring
    else:
        policy = rule_policy                                                #B2 already takes (obs, ctrl_step_num)
        drones, goals = args.drones or 1, args.goals or 1                   #default for the rule: 1 drone, 1 goal
        decision_steps = DECISION_STEPS                                     #rule decides at the same rate as MAPPO
        brain = None                                                        #rule flies drones directly
        messages = False                                                    #rule doesnt send messages
        wiring = "real"                                                     #rule has no brain

    r = evaluate(policy, drones, goals, args.seconds, args.episodes, args.seed, decision_steps, brain, messages, args.drop_p, wiring)   #run the test

    #print a summary (same format as the B2 script)
    print(f"\n{args.policy} | {drones} drone(s), {goals} goal(s), {args.episodes} episodes, {args.seconds:.0f} s, seed {args.seed}, brain {brain}, messages {messages}, drop_p {args.drop_p}")
    print(f"  success rate:   {r['success'] * 100:.0f}%")                   #episodes that collected ALL goals
    print(f"  goals/episode:  {r['goals']:.2f} of {goals}")                 #average goals collected
    print(f"  crash rate:     {r['crash'] * 100:.0f}%")                     #episodes that ended in a crash
    print(f"  avg time:       {r['time']:.1f} s")                           #shorter = finished faster (or crashed early)
    print(f"  avg return:     {r['return']:.2f}")                           #average total team reward
    print(f"  crash types:    {r['crash_types']}")                          #wall / floor / drone / none counts