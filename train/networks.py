"""
Actor and critic networks for MAPPO (Week 2, baseline B1).
Actor: one drones observation -> action distribution.
Critic: all drones observations -> team value (Only during training (CTDE)).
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

    def __init__(self, obs_dim=18, act_dim=4):
        """Args:
            obs_dim: num of observations in one drone 
            act_dim: num of actions (forward, sideways, up/down, turn)
        """
        super().__init__()
        self.net = mlp(obs_dim, act_dim)                            #obs -> average action
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))   #learned randomness (starts at std ~0.6)

    def dist(self, obs):
        """Action distribution for each observation.

        Args:
            obs: tensor of observations, shape (..., 18)
        
        Returns:
            Normal distribution over actions, shape (..., 4)
        """
        mean = torch.tanh(self.net(obs))            #average action (-1..1)
        std = self.log_std.exp().expand_as(mean)    #same randomness for every drone
        return torch.distributions.Normal(mean, std)

class Critic(nn.Module):
    """Centralized critic: every drones observation -> one team value (training only)."""

    def __init__(self, n_drones=2, obs_dim=18):
        """Args:
            n_drones: num of drones (inputs = n_drones x obs_dim)
            obs_dim: num of observation (18) in a drone
        """
        super().__init__()
        self.net = mlp(n_drones * obs_dim, 1)       #all obs joined -> 1 value

    def forward(self, obs_all):
        """Predict future team reward at this moment.

        Args:
            obs_all: every drones observation, shape (..., n_drones, 18)

        Returns:
            team value, shape(...)
        """
        joined = obs_all.flatten(start_dim=-2)      #(n_drones, 18) -> (n_drones * 18,)
        return self.net(joined).squeeze(-1)         #drop the size-1 last dimension

if __name__ == "__main__":
    #small test: random obs for 2 drones -> check shapes of actions and team value
    actor, critic = Actor(), Critic(n_drones=2)
    obs = torch.rand(2, 18)                                                  #fake observations for 2 drones
    d = actor.dist(obs)
    action = d.sample()                                                      #random action from the distribution
    print("action shape:", action.shape)                                     #expect (2, 4)
    print("log prob shape:", d.log_prob(action).sum(-1).shape)               #expect (2,), one per drone
    print("team value:", critic(obs).item())                                 #one number
    print("actor params:", sum(p.numel() for p in actor.parameters()))
    print("critic params:", sum(p.numel() for p in critic.parameters()))