"""
Goal-collection environment for fly-brain drone swarm (Week 2, updated Week 3).
N drones in a walled arena must collect goal points as a team.
Each drone senses with a 7-beam lidar (walls/drones) + a goal detector (7 rays: range + bearing)
+ its own position, heading & velocity, and is controlled by forward/sideways speed + yaw rate,
tracked by PID (PID also holds altitude). The policy decides every DECISION_STEPS control steps.
"""
import numpy as np                                                      

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary              #physics + drones
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl     #PID: velocity target -> motor speeds
from gym_pybullet_drones.utils.enums import DroneModel, Physics         #drone type + physics mode

#arena
ARENA = 2.0             #arena is -2..2 m in x & y (4 x 4 m)
FLY_Z = 1.0             #flight height m

#control
CTRL_HZ = 48            #control steps per s
SIM_HZ = 240            #physics steps per s
EPISODE_S = 20          #episode length s, shorter for early stages
DECISION_STEPS = 5      #control steps per policy decision (48 / 5 = ~9.6 decisions per s)

#actions (limits for forward/sideways speed & yaw rate)
MAX_VEL = 0.5           #max horizontal speed (m/s)
MAX_YAW_RATE = 1.0      #max turn rate (rad/s)
ACT_DIM = 3             #actions per drone: forward, sideways, turn
MSG_DIM = 4             #message size per drone (the AI chooses what 4 nums mean)

#sensing
N_RAYS = 7                  #lidar beams per drone (goal detector uses the same 7 directions)
RAY_FOV = np.deg2rad(40)    #lidar spread (40 deg)
RAY_LEN = 1.5               #lidar range m
DRONE_RADIUS = 0.1          #drone size for lidar hits m
OBS_DIM = 2 * N_RAYS + 6    #observation size per drone: 7 goal rays + 7 lidar beams + x, y + sin/cos heading + forward/side speed = 20

#reward
R_GOAL = 10.0           #per goal collected
R_COLLISION = -10.0     #per collision
R_STEP = -0.01          #per control step (-0.05 per decision)
R_ENERGY = 0.001        #scale of the small energy penalty
GOAL_RADIUS = 0.2       #how close a drone must get to collect a goal m

class GoalEnv:
    """N drones must collect G goals as a team in a walled arena."""

    def __init__(self, n_drones=2, n_goals=3, episode_s=EPISODE_S, gui=False, seed=0, decision_steps=DECISION_STEPS, messages=False, drop_p=0.0):
        """Create the simulator and one PID controller per drone.

        Args:
            n_drones: num of drones 
            n_goals: num of goals per episode
            episode_s: episode length in seconds 
            gui: True = open PyBullet window; False = don't open PyBullet window
            seed: random seed 
            decision_steps: control steps the same action is held for (5 = ~9.6 decisions per s)
            messages: True = drones send each other 4 nums every decision (w4)
            drop_p: chance each message is lost (0 = all arrive)
        """
        self.N = n_drones
        self.G = n_goals
        self.decision_steps = decision_steps        #control steps per decision
        self.max_steps = int(episode_s * CTRL_HZ)   #control steps per episode
        self.rng = np.random.default_rng(seed)      #random layouts
        self.msg_rng = np.random.default_rng(seed + 1)  #message drops (week 4), separate so layouts don't change with drop p

        self.messages = messages                                    #True = message channel on
        self.drop_p = drop_p                                        #chance each message is lost
        self.obs_dim = OBS_DIM + (MSG_DIM + 1 if messages else 0)   #20, or 25 with messages (4 avg message + 1 count)
        self.act_dim = ACT_DIM + (MSG_DIM if messages else 0)       #3, or 7 with messages (3 moves + 4 message)
        self.state_dim = 6 * n_drones + 3 * n_goals + 1     #global state size: 6 per drone + 3 per goal + time left

        self.sim = CtrlAviary(drone_model=DroneModel.CF2X,
                              num_drones=n_drones,
                              initial_xyzs=self._random_points(n_drones),   #replaced every reset
                              initial_rpys=np.zeros((n_drones, 3)),         #start angles (roll, pitch, yaw) = 0: flat & facing the +x direction
                              physics=Physics.PYB,
                              pyb_freq=SIM_HZ,
                              ctrl_freq=CTRL_HZ,
                              gui=gui,
                              obstacles=False)                              #self made obstacles

        self.pid = [DSLPIDControl(drone_model=DroneModel.CF2X) for _ in range(n_drones)]    #one PID per drone

    def _random_points(self, k, min_gap=0.5, margin=0.4):
        """Pick k random points at flight height, inside the arena and at least min_gap apart.

        Args:
            k: num of points
            min_gap: min dist between any two points m
            margin: dist to keep from walls m

        Returns:
            array of shape (k, 3) with x, y, z
        """
        pts = []
        while len(pts) < k:
            p = self.rng.uniform(-ARENA + margin, ARENA - margin, size=2)   #random x, y inside the walls
            if all(np.linalg.norm(p - q) >= min_gap for q in pts):          #not too close other points
                pts.append(p)
        ptsnp = np.array(pts)
        return np.column_stack([ptsnp, np.full(k, FLY_Z)])                  #add flight height as z

    def reset(self):
        """Start a new episode: rand starting point, rand goals, score cleared.

        Returns:
            observation of every drone, shape (n_drones, obs_dim)
        """
        points = self._random_points(self.N + self.G)           #drones + goals, all spread out
        self.sim.INIT_XYZS = points[:self.N]                    #drone start spots
        self.goals = points[self.N:]                            #goal spots
        self.collected = np.zeros(self.G, dtype=bool)           #no goals collected yet

        self.collected_by = np.full(self.G, -1)                 #credits drone for goal collected (-1 = none yet)
        self.last_action = np.zeros((self.N, ACT_DIM))          #no actions yet (energy penalty)

        state, _ = self.sim.reset()                             #rebuild sim at new spots
        for c in self.pid:
            c.reset()                                           #clear PID memory
        self.yaw_target = state[:, 9].copy()                    #current heading of each drone
        self.t = 0                                              #step counter
        self.state = state

        self.inbox = np.zeros((self.N, MSG_DIM + 1))            #no messages at start (clear messages)
        return self._get_obs()                                  #what each drone sees at the start

    def step(self, actions):
        """Move every drone one decision: the same action for decision_steps control steps (1/48 s each).

        Args:
            actions: shape (n_drones, 3), each value in -1..1:
                     [forward speed, sideways speed (left +), turn rate (left +)]

        Returns:
            obs: observation of all drones, shape (n_drones, obs_dim)
            reward: team reward, summed over the control steps of this decision
            done: True if all goals collected, a crash happened, or time is up
            info: dict with goals collected, the credit for those goals, crash flag + type, control step count
        """
        a = np.clip(np.asarray(actions, dtype=float), -1, 1)        #clip actions to -1..1

        move = a[:, :ACT_DIM]                                       #first 3 = flying
        if self.messages:
            self._send(a[:, ACT_DIM:])                              #last 4 = message (seen next decision)
        self.last_action = move                                     #energy penalty only on flying

        total = 0.0                                                 #team reward over this decision
        for _ in range(self.decision_steps):                        #hold the same action for k control steps
            reward, done, info = self._ctrl_step(move)              #one control step (1/48 s)
            total += reward
            if done:
                break                                               #episode over: stop early
        
        return self._get_obs(), total, done, info
    
    def _send(self, msgs):
        """Deliver each drones message to the other drones (some may be lost).

        Args:
            msgs: message per drone, shape (n_drones, 4), each -1..1
        """
        arrived = self.msg_rng.random((self.N, self.N)) >= self.drop_p  #arrived[j, i]: did drone i's message reach drone j
        np.fill_diagonal(arrived, False)                                #a drone doesnt message itself
        count = arrived.sum(1)                                          #num of messages each drone got
        avg = (arrived @ msgs) / np.maximum(count, 1)[:, None]          #average of arrived messages (0 if none)
        self.inbox = np.column_stack([avg, count / max(self.N - 1, 1)]) #+ count scaled 0..1

    def _ctrl_step(self, a):
        """Move every drone one control step (1/48 s) with the PID.

        Args:
            a: clipped actions, shape (n_drones, 3)

        Returns:
            reward: team reward for this control step
            done: True if all goals collected, a crash happened, or time is up
            info: same as step()
        """
        yaw = self.state[:, 9]                                              #current heading of each drone
        fwd = a[:, 0] * MAX_VEL                                             #forward speed (m/s)
        side = a[:, 1] * MAX_VEL                                            #sideways speed (m/s)
        vx = np.cos(yaw) * fwd - np.sin(yaw) * side                         #rotate drone directions -> world x
        vy = np.sin(yaw) * fwd + np.cos(yaw) * side                         #... -> world y

        self.yaw_target += a[:, 2] * MAX_YAW_RATE / CTRL_HZ                 #rotate: move the heading target a bit each step
        self.yaw_target = (self.yaw_target + np.pi) % (2 * np.pi) - np.pi   #keep heading between -pi and pi

        rpms = np.zeros((self.N, 4))                                        #motor speeds for each drone
        for j in range(self.N):
            rpms[j], _, _ = self.pid[j].computeControlFromState(
                control_timestep=self.sim.CTRL_TIMESTEP,
                state=self.state[j],
                target_pos=np.array([self.state[j, 0], self.state[j, 1], FLY_Z]),   #x, y = drone location (only speed matters), z = flight height (PID holds altitude)
                target_vel=np.array([vx[j], vy[j], 0.0]),                   #set velocity (no up/down)
                target_rpy=np.array([0.0, 0.0, self.yaw_target[j]]))        #set level, face target heading

        self.state, _, _, _, _ = self.sim.step(rpms)        #physics for one control step
        self.t += 1

        return self._reward_and_done()                      #goals, crashes, team reward

    def _ray_dirs(self):
        """Direction of every ray for all drones (40 degrees view).

        Returns:
            unit vectors, shape (n_drones, 7, 2)
        """
        offsets = np.linspace(-RAY_FOV / 2, RAY_FOV / 2, N_RAYS)            #angle of each ray vs the nose (-20,...,+20 deg)
        angles = self.state[:, 9:10] + offsets                              #world angle of each ray = heading + offset
        return np.stack([np.cos(angles), np.sin(angles)], axis=-1)          #angle -> (x, y) direction

    @staticmethod
    def _hit_circles(o, dirs, centers, r):
        """Distance along each ray to the first circle it hits (goals/drones).

        Args:
            o: ray start (drone x, y), shape (2,)
            dirs: ray directions, shape (7, 2)
            centers: circle centres (x, y), shape (k, 2)
            r: circle radius m

        Returns:
            dist per ray, shape (7,), RAY_LEN if nothing hit
        """
        if len(centers) == 0:
            return np.full(len(dirs), RAY_LEN)          #no circles -> every ray sees nothing
        
        w = centers - o                                 #vector from drone to each circle's center
        tc = dirs @ w.T                                 #dist along each ray to the point closest to each center

        d2 = (w ** 2).sum(1) - tc ** 2                  #squared sideways gap between the ray and each center
        hit = (d2 <= r ** 2) & (tc > 0)                 #hit if the gap is smaller than the radius & the circle is in front

        t = tc - np.sqrt(np.clip(r ** 2 - d2, 0, None)) #step back from the closest point to where the ray enters the circle
        t = np.where(hit, np.clip(t, 0, None), RAY_LEN) #rays that miss get full length

        return np.minimum(t.min(axis=1), RAY_LEN)       #per ray, keep the nearest circle hit (max = 1.5 m)

    @staticmethod
    def _hit_walls(o, dirs):
        """Distance along each ray to any wall.

        Args:
            o: ray spawn (drone x, y), shape (2,)
            dirs: ray directions, shape (7, 2)

        Returns:
            dist per ray, shape (7,), max RAY_LEN
        """
        t = np.full(len(dirs), RAY_LEN)     #every ray at full length (no wall seen)
        for ax in range(2):                 #ax 0 = x walls (left/right), ax 1 = y walls (front/back)
            d = dirs[:, ax]                 #how much each ray moves along this axis per 1 m of ray

            with np.errstate(divide="ignore", invalid="ignore"):        #hide divide-by-zero warnings when d = 0
                tw = np.where(d > 0, (ARENA - o[ax]) / d,               #moving +: gap to the +2 wall / d = dist along ray
                              np.where(d < 0, (-ARENA - o[ax]) / d,     #moving -: gap to the -2 wall / d = dist along ray (negative/negative = positive dist)
                                       np.inf))                         #d = 0 when parallel with a wall (dist = inf)

            t = np.minimum(t, tw)           #keep whichever is closer: earlier walls or current walls
        return t

    def _get_obs(self):
        """Build every drones observation.

        Returns:
            shape (n_drones, 20): 
                7 goal-detector rays, 
                7 lidar beams, 
                own x, y (scaled -1..1), 
                sin/cos heading, 
                forward/side speed
        """
        dirs = self._ray_dirs()                             #directions of all rays for all drones
        goals_left = self.goals[~self.collected, :2]        #locations of goals not collected (collected vanish)
        obs = np.zeros((self.N, OBS_DIM))                   #empty table: one row of 20 nums per drone

        for j in range(self.N):                             #build current drone observation
            o = self.state[j, :2]                           #where the rays spawn (drones current location)
            others = np.delete(self.state[:, :2], j, axis=0)#x, y of OTHER drone(s) (drone can't see itself)

            goal_d = self._hit_circles(o, dirs[j], goals_left, GOAL_RADIUS) #goal detector: per ray, distance to the nearest goal
            obst_d = np.minimum(self._hit_walls(o, dirs[j]),                #lidar: per beam, distance to the nearest wall
                                self._hit_circles(o, dirs[j], others, DRONE_RADIUS))    #or other drone, (whichever is closer)

            yaw = self.state[j, 9]                          #current drones facing (rad)
            vx, vy = self.state[j, 10:12]                   #current drones velocity in world x, y (m/s)
            v_fwd = np.cos(yaw) * vx + np.sin(yaw) * vy     #world -> drone: speed toward its nose (opposite of _ctrl_step())
            v_side = -np.sin(yaw) * vx + np.cos(yaw) * vy   #world -> drone: speed to its left

            obs[j] = np.concatenate([goal_d / RAY_LEN,      #7 goal-detector rays: 0 = on goal, <1 = goal seen, 1 = no goal within 1.5 m
                                     obst_d / RAY_LEN,      #7 lidar beams (walls/drones): ~0.07 = crash (0.1 m), <1 = drone/wall ahead, 1 = clear for 1.5 m
                                     [o[0] / ARENA,         #own x: -1 = left wall, 1 = right wall
                                      o[1] / ARENA,         #own y: -1 = back wall, 1 = front wall
                                      np.sin(yaw),          #heading as sin & cos (no jump at -pi/pi)
                                      np.cos(yaw),
                                      v_fwd / MAX_VEL,      #forward speed: max forward = 1 & max backward = -1
                                      v_side / MAX_VEL]])   #sideways speed: max left = 1, max right = -1
            
        if self.messages:                           #if message channel on
            obs = np.hstack([obs, self.inbox])      #add 4 avg message + count -> shape (N, 25)

        return obs                                  #all observations, shape (N, 20) or (N, 25) with messages

    def global_state(self):
        """Full state for the centralized critic (training only, drones never see it).

        Returns:
            shape (state_dim,): 
                per drone: x, y (scaled -1..1), sin/cos heading, world vx, vy (scaled by MAX_VEL)
                per goal: x, y (scaled -1..1), collected (1 = yes)
                time left (1 = start, 0 = time up)
        """
        yaw = self.state[:, 9]                                              #heading of every drone
        drones = np.column_stack([self.state[:, 0] / ARENA,                 #x
                                  self.state[:, 1] / ARENA,                 #y
                                  np.sin(yaw), np.cos(yaw),                 #heading
                                  self.state[:, 10] / MAX_VEL,              #world vx
                                  self.state[:, 11] / MAX_VEL])             #world vy
        goals = np.column_stack([self.goals[:, :2] / ARENA,                 #goal x, y
                                 self.collected.astype(float)])             #1 = already collected
        time_left = 1.0 - self.t / self.max_steps                           #lets the critic know when time runs out

        return np.concatenate([drones.ravel(), goals.ravel(), [time_left]])

    def _reward_and_done(self):
        """Check goals and crashes after a control step, and get team reward.

        Returns:
            reward: one num for the team
            done: True if all goals collected, a crash happened, or time is up
            info: extra details (goals collected, which drone got them, crash + crash type, control steps)
        """
        pos = self.state[:, :3]                                     #every drones x, y, z coords
        reward = R_STEP                                             #small cost every step (0.01)
        reward -= R_ENERGY * float((self.last_action ** 2).sum())   #energy cost: sum of squared actions x 0.001 (harder flying = bigger cost)

        #goals: any drone within GOAL_RADIUS (from above) collects it
        for g in np.flatnonzero(~self.collected):                           #for each goal still in the arena
            dist = np.linalg.norm(pos[:, :2] - self.goals[g, :2], axis=1)   #every drones distance to goal g

            if dist.min() <= GOAL_RADIUS:                                   #if goal clsoe enough
                self.collected[g] = True                                    #collect goal and it disappears
                self.collected_by[g] = int(dist.argmin())                   #note the drone got it
                reward += R_GOAL                                            #+10 for collecting goal

        #collision: wall, floor, or drone
        hit_wall = np.any(np.abs(pos[:, :2]) > ARENA - DRONE_RADIUS)        #out of bounds => hit wall
        hit_floor = np.any(pos[:, 2] < 0.1)                                 #too low = hit floor
        gaps = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)   #distance between drones
        np.fill_diagonal(gaps, np.inf)                                      #ignore drone distance from comparing itself
        hit_drone = gaps.min() < 2 * DRONE_RADIUS                           #two drones touching (collision)
        crashed = bool(hit_wall or hit_floor or hit_drone)
        crash_type = "drone" if hit_drone else "wall" if hit_wall else "floor" if hit_floor else "none"     #first match if more than one

        if crashed:
            reward += R_COLLISION       #-10 for collision

        done = bool(self.collected.all() or crashed or self.t >= self.max_steps)    #is the episode over? (all goals, crash, or time up)
        info = {"goals": int(self.collected.sum()),             #goals collected
                "collected_by": self.collected_by.copy(),       #credit for which drone collected the goal (-1 = not collected)
                "crashed": crashed,                             #if collision occured
                "crash_type": crash_type,                       #"wall", "floor", "drone" or "none"
                "t": self.t}                                    #control steps so far (seconds = t / 48)

        return reward, done, info

if __name__ == "__main__":
    #random-action test: 2 drones, 3 goals, 3 episodes -> episodes should end by crash or time, no errors
    env = GoalEnv(n_drones=2, n_goals=3, episode_s=5, gui=False)
    for ep in range(3):
        obs = env.reset()
        total, done, t = 0.0, False, 0
        while not done:
            actions = env.rng.uniform(-1, 1, size=(2, ACT_DIM))         #random actions for both drones
            obs, reward, done, info = env.step(actions)
            total += reward
            t += 1
        print(f"ep {ep}: {t} decisions | reward {total:.2f} | obs shape {obs.shape} | state shape {env.global_state().shape} | {info}")