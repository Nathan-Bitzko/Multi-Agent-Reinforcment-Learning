
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.agents.agent import NNPolicy, AgentFromPolicy, AgentPair
from overcooked_ai_py.agents.benchmarking import AgentEvaluator
from overcooked_ai_py.visualization.state_visualizer import StateVisualizer
import gym
import numpy as np
# import torch
from gym.envs.registration import register

# register(
#     id="Overcooked-v0",
#     entry_point="overcooked_ai_py.mdp.overcooked_env:OvercookedEnv",
# )

# Use built-in generator for "cramped_room"
layout = "cramped_room"
reward_shaping = {
    "PLACEMENT_IN_POT_REW": 3,
    "DISH_PICKUP_REWARD": 3,
    "SOUP_PICKUP_REWARD": 5
}
horizon = 400
mdp = OvercookedGridworld.from_layout_name(layout, rew_shaping_params=reward_shaping)
base_env = OvercookedEnv.from_mdp(mdp, horizon=horizon, info_level=0)
env = gym.make("Overcooked-v0", base_env=base_env, featurize_fn=base_env.featurize_state_mdp)

# Reset and get example observation
obs = env.reset()
print("Example Observation (per agent):")
for agent_id, ob in obs.items():
    print(f"Agent {agent_id}:")
    # print(np.round(ob[:10], 3))  # Print first 10 values for readability
    print(f"Shape: {np.array(ob).shape}\n")

# Show valid discrete actions
print("Example Actions (one per agent):")
example_actions = {agent_id: np.random.randint(6) for agent_id in obs}
print(example_actions)
