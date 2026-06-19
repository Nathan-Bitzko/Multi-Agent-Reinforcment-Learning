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
import sys
import json

### Environment setup ###

## Swap between the 3 layouts here:
# layout = "cramped_room"
# layout = "coordination_ring"
# layout = "counter_circuit_o_1order"

## Reward shaping is disabled by default; i.e., only the sparse rewards are
## included in the reward returned by the enviornment).  If you'd like to do
## reward shaping (recommended to make the task much easier to solve), this
## data structure provides access to a built-in reward-shaping mechanism within
## the Overcooked environment.  You can, of course, do your own reward shaping
## in lieu of, or in addition to, using this structure. The shaped rewards
## provided by this structure will appear in a different place (see below)
reward_shaping = {
    "PLACEMENT_IN_POT_REW": 3,
    "DISH_PICKUP_REWARD": 3,
    "SOUP_PICKUP_REWARD": 5
}

# Length of Episodes.  Do not modify for your submission!
# Modification will result in a grading penalty!
horizon = 400

folder = sys.argv[1]
name = sys.argv[2]

params = None
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), folder, name + "_params.json"), 'r') as f:
    params = json.load(f)

layout = params["env"]

# Build the environment.  Do not modify!
mdp = OvercookedGridworld.from_layout_name(layout, rew_shaping_params=reward_shaping)
base_env = OvercookedEnv.from_mdp(mdp, horizon=horizon, info_level=0)
env = gym.make("Overcooked-v0", base_env=base_env, featurize_fn=base_env.featurize_state_mdp)

# Reset and get example observation
obs = env.reset()
agent = MAPPO(env, **params["args"])
agent.train_loop()

results = []
total = 0
for i in range(100):
    r = agent.run(env)
    total += r
    results.append(r)
print(str(results))
print(f"reward over 100 {total}")
print(f"avg reward over 100 {total / 100}")

agent.ep_metrics["s_over_100"] = results

save_name = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder, name + "_model.pkl")
agent.save(save_name)

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), folder, name + ".json"), "w") as f:
    json.dump(agent.ep_metrics, f, indent=2)




# results = []
# total = 0
# for i in range(100):
#     r = agent.run()
#     total += r
#     results.append(r)
# print(str(results))
# print(f"avg reward over 100 {total / 100}")
# save_name = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder, name + "_model.pkl")
# agent.save(save_name)

# data = {
#     "ep_rewards": agent.ep_totals,
#     "tests": agent.test_results,
#     "100_runs": results
# }

# with open(os.path.join(folder, name + ".json"), "w") as f:
#     json.dump(data, f, indent=2)


