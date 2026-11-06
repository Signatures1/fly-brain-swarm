"""
PID + rule baseline (B2) for the goal-collection environment (Week 2).
Each drone uses only its own observation (no learning, no messages):
avoid walls/drones, turn toward any goal it sees, otherwise search.
The enviroments PID then flies the chosen velocity. This is the lower bound to beat.
"""
import numpy as np

from envs.goal_env import GoalEnv, N_RAYS, RAY_FOV, RAY_LEN, CTRL_HZ

DANGER = 0.4            #drone/wall within range in m (avoid)
SEARCH_FWD = 0.8        #forward speed while searching (80% of max): cover the arena quickly
SEARCH_TURN = 0.15      #turn rate while searching (15% of max), positive = turn left, negative = turn right; walls turn it via Rule 2
ALT_GAIN = 3.0          #altitude correction strength: up/down action = 3 x height error (0.1 m off -> 30% climb/descend)
SCAN_AMP = 1.0          #how hard to sweep the nose left/right while searching 
SCAN_PERIOD = 2.0       #one full left-right sweep every 2 s

RAY_ANGLES = np.linspace(-RAY_FOV / 2, RAY_FOV / 2, N_RAYS)        #angle of each ray vs the nose: ray 0 = right, ray 6 = left

def rule_action(obs, ctrl_step_num=0):
    """Pick one drones action from its own observation.

    Args:
        obs: one drones observation, shape (18,)
        ctrl_step_num: sets where the scan sweep is

    Returns:
        action, shape (4,): [forward, sideways, up/down, turn], each -1..1
    """
    goal_d = obs[:N_RAYS] * RAY_LEN                 #goal distance per ray m
    obst_d = obs[N_RAYS:2 * N_RAYS] * RAY_LEN       #obstacle distance per ray m
    alt = obs[2 * N_RAYS]                           #altitude (1 = flight height)

    vz = np.clip(ALT_GAIN * (1.0 - alt), -1, 1)     #Rule 1. hold altitude: too low -> up, too high -> down

    if obst_d.min() < DANGER:                           #Rule 2. danger: drone/wall close ahead
        right_side = obst_d[:N_RAYS // 2].min()         #closest obstacle on the right rays
        left_side = obst_d[N_RAYS // 2 + 1:].min()      #closest obstacle on the left rays
        turn = 1.0 if right_side < left_side else -1.0  #turn away from the obstacles side
        return np.array([0.0, 0.0, vz, turn])           #stop moving forward and turn

    if goal_d.min() < RAY_LEN:                                      #Rule 3. goal seen
        i = int(goal_d.argmin())                                    #ray that sees the closest goal
        turn = np.clip(RAY_ANGLES[i] / (RAY_FOV / 2), -1, 1)        #face the ray (edge ray -> full turn)
        fwd = 1.0 if abs(RAY_ANGLES[i]) < np.deg2rad(10) else 0.5   #full speed if nearly straight ahead
        return np.array([fwd, 0.0, vz, turn])

    scan = SCAN_AMP * np.sin(2 * np.pi * ctrl_step_num / (SCAN_PERIOD * CTRL_HZ))   #sweep the nose left/right over time
    return np.array([SEARCH_FWD, 0.0, vz, SEARCH_TURN + scan])                      #Rule 4. nothing seen: fly forward while scanning

def rule_policy(obs_all, ctrl_step_num=0):
    """Apply the rule to every drone SEPARATELY 
    (decentralized: each uses only its own observations).

    Args:
        obs_all: all drone observations, shape (n_drones, 18)
        ctrl_step_num: sets where the scan sweep is

    Returns:
        actions, shape (n_drones, 4)
    """
    return np.array([rule_action(o, ctrl_step_num) for o in obs_all])      #one action per drone, shape (n_drones, 4)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="evaluate the PID + rule baseline")
    parser.add_argument("--drones", type=int, default=1)                    #how many drones
    parser.add_argument("--goals", type=int, default=1)                     #how many goals
    parser.add_argument("--episodes", type=int, default=100)                #how many episodes to average over
    parser.add_argument("--seconds", type=float, default=20)                #episode length
    parser.add_argument("--gui", action="store_true")                       #add --gui to watch
    args = parser.parse_args()

    env = GoalEnv(n_drones=args.drones, n_goals=args.goals, episode_s=args.seconds, gui=args.gui, seed=0)
    goals, success, crashes, times, returns = [], [], [], [], []           #one entry per episode
    for ep in range(args.episodes):
        obs = env.reset()
        done, ctrl_step_num, total = False, 0, 0.0
        while not done:
            obs, reward, done, info = env.step(rule_policy(obs, ctrl_step_num))   #every drone acts, sim moves one step
            ctrl_step_num += 1
            total += reward
        goals.append(info["goals"])                                         #goals collected this episode
        success.append(info["goals"] == args.goals)                         #collected ALL goals?
        crashes.append(info["crashed"])                                     #crashed this episode?
        times.append(ctrl_step_num / CTRL_HZ)                               #episode length in seconds
        returns.append(total)                                               #total team reward

    print(f"\nPID + rule | {args.drones} drone(s), {args.goals} goal(s), {args.episodes} episodes, {args.seconds:.0f} s")
    print(f"  success rate:   {np.mean(success) * 100:.0f}%")
    print(f"  goals/episode:  {np.mean(goals):.2f} of {args.goals}")
    print(f"  crash rate:     {np.mean(crashes) * 100:.0f}%")
    print(f"  avg time:       {np.mean(times):.1f} s")
    print(f"  avg return:     {np.mean(returns):.2f}")