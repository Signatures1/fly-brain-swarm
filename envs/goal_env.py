"""
Goal-collection environment for fly-brain drone swarm (Week 2).
N drones in a walled arena must collect goal points as a team.
Each drone sees only 7 forward rays + its own altitude/velocity,
and is controlled by velocity targets (vx, vy, vz, yaw rate) tracked by PID.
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

#actions (limits for vx, vy, vz, yaw rate)
MAX_VEL = 0.5           #max horizontal speed (m/s)
MAX_VZ = 0.3            #max vertical speed (m/s)
MAX_YAW_RATE = 1.0      #max turn rate (rad/s)

#sensing
N_RAYS = 7                  #rays per drone
RAY_FOV = np.deg2rad(40)    #total spread of the rays (40 deg)
RAY_LEN = 1.5               #ray length m
DRONE_RADIUS = 0.1          #drone size for ray hits m
OBS_DIM = 2 * N_RAYS + 4    #observation size per drone: 7 goal rays + 7 obstacle rays + altitude + 3 speeds = 18

#reward
R_GOAL = 10.0           #per goal collected
R_COLLISION = -10.0     #per collision
R_STEP = -0.01          #per step 
R_ENERGY = 0.001        #scale of the small energy penalty
GOAL_RADIUS = 0.2       #how close a drone must get to collect a goal m

class GoalEnv:
    """N drones must collect G goals as a team in a walled arena."""

    def __init__(self, n_drones=2, n_goals=3, episode_s=EPISODE_S, gui=False, seed=0):
        """Create the simulator and one PID controller per drone.

        Args:
            n_drones: number of drones 
            n_goals: number of goals per episode
            episode_s: episode length in seconds 
            gui: True = open PyBullet window; False = don't open PyBullet window
            seed: random seed 
        """
        self.N = n_drones
        self.G = n_goals
        self.max_steps = int(episode_s * CTRL_HZ)   #control steps per episode
        self.rng = np.random.default_rng(seed)      #random layouts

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
            observation of every drone, shape (n_drones, 18)
        """
        points = self._random_points(self.N + self.G)                        #drones + goals, all spread out
        self.sim.INIT_XYZS = points[:self.N]                                 #drone start spots
        self.goals = points[self.N:]                                         #goal spots
        self.collected = np.zeros(self.G, dtype=bool)                        #no goals collected yet

        self.collected_by = np.full(self.G, -1)                              #credits drone for goal collected (-1 = none yet)
        self.last_action = np.zeros((self.N, 4))                             #no actions yet (energy penalty)

        state, _ = self.sim.reset()                                          #rebuild sim at new spots
        for c in self.pid:
            c.reset()                                                        #clear PID memory
        self.yaw_target = state[:, 9].copy()                                 #current heading of each drone
        self.t = 0                                                           #step counter
        self.state = state
        return self._get_obs()                                               #what each drone sees at the start

    def step(self, actions):
        """Move every drone one control step (1/48 s).

        Args:
            actions: shape (n_drones, 4), each value in -1..1:
                     [forward speed, sideways speed (left +), up/down speed, turn rate (left +)]

        Returns:
            obs: observation of all drones, shape (n_drones, 18)
            reward: team reward for this step
            done: True if all goals collected, a crash happened, or time is up
            info: dict with goals collected, the credit for those goals, and crash flag
        """
        a = np.clip(np.asarray(actions, dtype=float), -1, 1)                  #clip actions to -1..1
        self.last_action = a                                                  #saved for the energy penalty

        yaw = self.state[:, 9]                                                #current heading of each drone
        fwd = a[:, 0] * MAX_VEL                                               #forward speed (m/s)
        side = a[:, 1] * MAX_VEL                                              #sideways speed (m/s)
        vx = np.cos(yaw) * fwd - np.sin(yaw) * side                           #rotate drone directions -> world x
        vy = np.sin(yaw) * fwd + np.cos(yaw) * side                           #... -> world y
        vz = a[:, 2] * MAX_VZ                                                 #up/down speed (m/s)

        self.yaw_target += a[:, 3] * MAX_YAW_RATE / CTRL_HZ                   #rotate: move the heading target a bit each step
        self.yaw_target = (self.yaw_target + np.pi) % (2 * np.pi) - np.pi     #keep heading between -pi and pi

        rpms = np.zeros((self.N, 4))                                          #motor speeds for each drone
        for j in range(self.N):
            rpms[j], _, _ = self.pid[j].computeControlFromState(
                control_timestep=self.sim.CTRL_TIMESTEP,
                state=self.state[j],
                target_pos=self.state[j, :3],                                 #drone location 
                target_vel=np.array([vx[j], vy[j], vz[j]]),                   #set velocity
                target_rpy=np.array([0.0, 0.0, self.yaw_target[j]]))          #set level, face target heading

        self.state, _, _, _, _ = self.sim.step(rpms)                          #physics for one control step
        self.t += 1
        reward, done, info = self._reward_and_done()                          #goals, crashes, team reward
        
        return self._get_obs(), reward, done, info

    def _ray_dirs(self):
        """Direction of every ray for all drones (40 degrees view).

        Returns:
            unit vectors, shape (n_drones, 7, 2)
        """
        offsets = np.linspace(-RAY_FOV / 2, RAY_FOV / 2, N_RAYS)              #angle of each ray vs the nose (-20,...,+20 deg)
        angles = self.state[:, 9:10] + offsets                                #world angle of each ray = heading + offset
        return np.stack([np.cos(angles), np.sin(angles)], axis=-1)            #angle -> (x, y) direction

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
            return np.full(len(dirs), RAY_LEN)                  #no circles -> every ray sees nothing
        
        w = centers - o                                         #vector from drone to each circle's center
        tc = dirs @ w.T                                         #dist along each ray to the point closest to each center

        d2 = (w ** 2).sum(1) - tc ** 2                          #squared sideways gap between the ray and each center
        hit = (d2 <= r ** 2) & (tc > 0)                         #hit if the gap is smaller than the radius & the circle is in front

        t = tc - np.sqrt(np.clip(r ** 2 - d2, 0, None))         #step back from the closest point to where the ray enters the circle
        t = np.where(hit, np.clip(t, 0, None), RAY_LEN)         #rays that miss get full length

        return np.minimum(t.min(axis=1), RAY_LEN)               #per ray, keep the nearest circle hit (max = 1.5 m)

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
            shape (n_drones, 18): 
                7 goal rays, 
                7 obstacle rays, 
                altitude, 
                forward/side/vertical speed (all scaled ~0..1)
        """
        dirs = self._ray_dirs()                             #directions of all rays for all drones
        goals_left = self.goals[~self.collected, :2]        #locations of goals not collected (collected vanish)
        obs = np.zeros((self.N, OBS_DIM))                   #empty table: one row of 18 numbers per drone

        for j in range(self.N):                                               #build current drone observation
            o = self.state[j, :2]                                             #where the rays spawn (drones current location)
            others = np.delete(self.state[:, :2], j, axis=0)                  #x, y of OTHER drone(s) (drone can't see itself)

            goal_d = self._hit_circles(o, dirs[j], goals_left, GOAL_RADIUS)   #per ray: distance to the nearest goal
            obst_d = np.minimum(self._hit_walls(o, dirs[j]),                  #per ray: distance to the nearest wall
                                self._hit_circles(o, dirs[j], others, DRONE_RADIUS))   #or other drone, (whichever is closer)

            yaw = self.state[j, 9]                          #current drones facing (rad)
            vx, vy, vz = self.state[j, 10:13]               #current drones velocity in world x, y, z (m/s)
            v_fwd = np.cos(yaw) * vx + np.sin(yaw) * vy     #world -> drone: speed toward its nose (opposite of step())
            v_side = -np.sin(yaw) * vx + np.cos(yaw) * vy   #world -> drone: speed to its left

            obs[j] = np.concatenate([goal_d / RAY_LEN,              #7 goal rays: 0 = on goal, <1 = goal seen, 1 = no goal within 1.5 m
                                     obst_d / RAY_LEN,              #7 obstacle rays (walls/drones): 0 = crash, <1 = drone/wall ahead, 1 = clear for 1.5 m
                                     [self.state[j, 2] / FLY_Z,     #altitude m / flight height = 1 if at correct height
                                      v_fwd / MAX_VEL,              #forward speed: max forward = 1 & max backward = -1
                                      v_side / MAX_VEL,             #sideways speed: max left = 1, max right = -1
                                      vz / MAX_VZ]])                #vertical speed, max speed = 1, max down = -1
            
        return obs          #all observations, shape (N, 18)

    def _reward_and_done(self):
        """Check goals and crashes after a step, and get team reward.

        Returns:
            reward: one number for the team
            done: True if all goals collected, a crash happened, or time is up
            info: extra details (goals collected, which drone got them, crash)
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

        if crashed:
            reward += R_COLLISION       #-10 for collision

        done = bool(self.collected.all() or crashed or self.t >= self.max_steps)    #is the episode over? (all goals, crash, or time up)
        info = {"goals": int(self.collected.sum()),             #goals collected
                "collected_by": self.collected_by.copy(),       #credit for which drone collected the goal (-1 = not collected)
                "crashed": crashed}                             #if collision occured

        return reward, done, info

if __name__ == "__main__":
    #random-action test: 2 drones, 3 goals, 3 episodes -> episodes should end by crash or time, no errors
    env = GoalEnv(n_drones=2, n_goals=3, episode_s=5, gui=False)
    for ep in range(3):
        obs = env.reset()
        total, done, t = 0.0, False, 0
        while not done:
            actions = env.rng.uniform(-1, 1, size=(2, 4))                   #random actions for both drones
            obs, reward, done, info = env.step(actions)
            total += reward
            t += 1
        print(f"ep {ep}: {t} steps | reward {total:.2f} | obs shape {obs.shape} | {info}")