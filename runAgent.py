from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.agents.agent import NNPolicy, AgentFromPolicy, AgentPair
from overcooked_ai_py.agents.benchmarking import AgentEvaluator
from overcooked_ai_py.visualization.state_visualizer import StateVisualizer
import gym
import numpy as np
import torch
from PIL import Image
import os
from IPython.display import display, Image as IPImage
from qmix import QMIX
from mappo import MAPPO
import json
import sys
# import pandas as pd


## Swap between the 3 layouts here:
layout = "cramped_room"
# layout = "coordination_ring"
# layout = "counter_circuit_o_1order"

folder = "cramped_room_base"
name = "cramped_room_base_model.pkl"
# folder = "coordination_ring_base"
# name = "coordination_ring_base_model.pkl"

reward_shaping = {
    "PLACEMENT_IN_POT_REW": 3,
    "DISH_PICKUP_REWARD": 3,
    "SOUP_PICKUP_REWARD": 5
}

horizon = 400

# Build the environment.  Do not modify!
mdp = OvercookedGridworld.from_layout_name(layout, rew_shaping_params=reward_shaping)
base_env = OvercookedEnv.from_mdp(mdp, horizon=horizon, info_level=0)
env = gym.make("Overcooked-v0", base_env=base_env, featurize_fn=base_env.featurize_state_mdp)

# params = {
#     "folder": "coordination_ring_base",
#     "name": "coordination_ring_base",
#     "args": {},
#     "env": "coordination_ring"
# }

params ={
    "folder": "cramped_room_base",
    "name": "cramped_room_base",
    "args": {},
    "env": "cramped_room"
}

agent = MAPPO(env, **params["args"])
load_name = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder, name)
agent.load(load_name)

results = []
total = 0
for i in range(100):
    r = agent.run(env)
    total += r
    results.append(r)
print(str(results))
print(f"avg soups delivered over 100 runs {total / 100}")
