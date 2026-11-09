"""
Actor and critic networks for MAPPO (Week 2, baseline B1).
Actor: one drones observation -> action distribution.
Critic: global state (all drones + goals + time left) -> team value (Only during training (CTDE)).
"""
import torch
import torch.nn as nn

HIDDEN = 64         #neurons per hidden layer

def mlp(in_dim, out_dim):
    """Small 2-hidden-layer network: input -> 64 -> 64 -> output.

    Args:
        in_dim: num of inputs
        out_dim: num of outputs
    
    Returns:
        the network (torch seq)
    """
    return nn.Sequential(
        nn.Linear(in_dim, HIDDEN), nn.Tanh(),       #layer 1: weighted sums, (squash: -1..1)
        nn.Linear(HIDDEN, HIDDEN), nn.Tanh(),       #layer 2
        nn.Linear(HIDDEN, out_dim),                 #output layer (no squash)
    )

class Actor(nn.Module):
    """Policy shared by every drone: own observation -> action distribution."""

    def __init__(self, obs_dim, act_dim):
        """Args:
            obs_dim: num of observations in one drone (env.obs_dim)
            act_dim: num of actions (forward, sideways, turn) (env.act_dim)
        """
        super().__init__()
        self.net = mlp(obs_dim, act_dim)                            #obs -> average action
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))   #learned randomness (starts at std ~0.6)

    def dist(self, obs):
        """Action distribution for each observation.

        Args:
            obs: tensor of observations, shape (..., obs_dim)
        
        Returns:
            Normal distribution over actions, shape (..., act_dim)
        """
        mean = torch.tanh(self.net(obs))            #average action (-1..1)
        std = self.log_std.exp().expand_as(mean)    #same randomness for every drone
        return torch.distributions.Normal(mean, std)

class Critic(nn.Module):
    """Centralized critic: global state -> one team value (training only)."""

    def __init__(self, state_dim):
        """Args:
            state_dim: size of the global state (env.state_dim)
        """
        super().__init__()
        self.net = mlp(state_dim, 1)                #global state -> 1 value

    def forward(self, state):
        """Predict future team reward at this moment.

        Args:
            state: global state from env.global_state(), shape (..., state_dim)

        Returns:
            team value, shape(...)
        """
        return self.net(state).squeeze(-1)          #drop the size-1 last dimension

if __name__ == "__main__":
    #small test: random obs for 2 drones + random global state -> check shapes of actions and team value
    obs_dim, act_dim, state_dim = 20, 3, 22                                  #2 drones, 3 goals (same as GoalEnv)
    actor, critic = Actor(obs_dim, act_dim), Critic(state_dim)
    obs = torch.rand(2, obs_dim)                                             #fake observations for 2 drones
    d = actor.dist(obs)
    action = d.sample()                                                      #random action from the distribution
    print("action shape:", action.shape)                                     #expect (2, 3)
    print("log prob shape:", d.log_prob(action).sum(-1).shape)               #expect (2,), one per drone
    print("team value:", critic(torch.rand(state_dim)).item())               #one num
    print("actor params:", sum(p.numel() for p in actor.parameters()))
    print("critic params:", sum(p.numel() for p in critic.parameters()))
