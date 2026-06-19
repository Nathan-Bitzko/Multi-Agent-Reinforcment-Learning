	# def roll(self, sequence, hidden_state):
	# 	probs = torch.tensor(sequence.shape[0], 6)
	# 	for i in range(sequence.shape[0]):
	# 		prob, hidden_state = self.forward(s)

	# def roll(self, state, done):
	# 	hidden = torch.zeros(size=(self.num_layers, 1, self.hidden_dim))
	# 	vals = torch.zeros(size=(state.shape[0], state.shape[1], 1))
	# 	for i in range(state.shape[1]):
	# 		temp, hidden = self.forward(torch.unsqueeze(state[:,i,:], dim=1), hidden)
	# 		vals[:,i,:] = torch.squeeze(temp, dim=1)
	# 		hidden = hidden * (1 - done[i])
	# 	return vals, hidden

	# def roll(self, state, done):
	# 	hidden = torch.zeros(size=(self.num_layers, 1, self.hidden_dim))
	# 	acts = torch.zeros(size=(state.shape[0], state.shape[1], 6))
	# 	for i in range(state.shape[1]):
	# 		temp, hidden = self.forward(torch.unsqueeze(state[:,i,:], dim=1), hidden)
	# 		acts[:,i,:] = torch.squeeze(temp, dim=1)
	# 		hidden = hidden * (1 - done[i])
	# 	return acts, hidden

# my implemetation of this was a mess. i actually implemented 3 times making it 
# pregrssivly easier to read and debug before i got it working with out issue.
# ended up having a lot of conversations with ai trying to debug and fix things though.
# https://chatgpt.com/share/687db090-5e14-8011-8883-324f29cce839
# https://chatgpt.com/share/687db135-a6c0-8011-b140-a5ab04bd2ab0
# https://chatgpt.com/share/687db16c-0ff8-8011-808d-11098084f535
# https://chatgpt.com/share/687db185-e330-8011-a417-d48040546dea
# https://chatgpt.com/share/687db1a1-1a10-8011-947c-e7f8d5d4b394

# based on this paper https://arxiv.org/abs/2103.01955

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import random
import matplotlib.pyplot as plt
import math


class Actor(nn.Module):
	def __init__(self, state_dim=96, action_dim=6, hidden_dim=128, num_layers=1, states=None):
		super(Actor, self).__init__()
		self.hidden_dim = hidden_dim
		self.num_layers = num_layers

		self.lay1 = nn.Linear(state_dim, hidden_dim)
		self.relu1 = nn.ReLU()
		self.lay2 = nn.Linear(hidden_dim, hidden_dim)
		self.relu2 = nn.ReLU()
		self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=num_layers)
		self.relu3 = nn.ReLU()
		self.lay3 = nn.Linear(hidden_dim, action_dim)

		if states != None:
			self.load_state_dict(states)

	def forward(self, state, hidden_state):
		x = self.lay1(state)
		x = self.relu1(x)
		x = self.lay2(x)
		x = self.relu2(x)
		x, y = self.gru(x, hidden_state)
		x = self.relu3(x)
		x = self.lay3(x)
		x = F.softmax(x, dim=1)
		return x, y

	
class Critic(nn.Module):
	def __init__(self, state_dim=100, hidden_dim=128, num_layers=1, states=None):
		super(Critic, self).__init__()
		self.hidden_dim = hidden_dim
		self.num_layers = num_layers

		self.lay1 = nn.Linear(state_dim, hidden_dim)
		self.relu1 = nn.ReLU()
		self.lay2 = nn.Linear(hidden_dim, hidden_dim)
		self.relu2 = nn.ReLU()
		self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=num_layers)
		self.relu3 = nn.ReLU()
		self.lay3 = nn.Linear(hidden_dim, 1)

		if states != None:
			self.load_state_dict(states)

	def forward(self, state, hidden_state):
		x = self.lay1(state)
		x = self.relu1(x)
		x = self.lay2(x)
		x = self.relu2(x)
		x, y = self.gru(x, hidden_state)
		x = self.relu3(x)
		x = self.lay3(x)
		return x, y

class Rollouts:
	def __init__(self, size):
		self.chunks = []
		self.mini_batch_size = size

	def insert(self, observations, old_log_probs, actions, ep_done, rewards, values, advantages, r_to_go, act_hid, crit_hid, states):
		self.chunks.append([observations, old_log_probs, actions, ep_done, rewards, values, advantages, r_to_go, act_hid, crit_hid, states])

	def sample(self):
		return random.sample(self.chunks, self.mini_batch_size)
	
	def reset(self):
		self.chunks = []


class MAPPO:
	def __init__(self, env, num_steps=1000, credit_type=None, batch_size=10, T=400, mini_batch=40, epochs=8, learn_rate=0.001, gamma=0.99, lam=0.95, chunk_len=100, actor_clip=0.2, critic_clip=0.2, sigma=0.02):
		self.gamma = gamma
		self.lam = lam
		self.chunk_len = chunk_len
		self.actor_clip = actor_clip
		self.critic_clip = critic_clip
		self.sigma = sigma
		self.learn_rate = learn_rate
		self.env = env
		self.num_steps = num_steps
		self.batch_size = batch_size
		self.T = T
		self.mini_batch = mini_batch
		self.num_agents = 2
		self.epoch = epochs
		self.credit_type = credit_type

		self.buff = Rollouts(mini_batch)

		self.shared_actor = Actor()
		self.shared_critic = Critic()
		self.opt1 = optim.Adam(self.shared_actor.parameters(), lr=self.learn_rate)
		self.opt2 = optim.Adam(self.shared_critic.parameters(), lr=self.learn_rate)

		self.ep_count = -1

		self.ep_metrics = {
			"sparse_1": [],
			"sparse_2": [],
			"shaped_1": [],
			"shaped_2": [],
			"shaped": [],
			"sparse": []
		}

		self.mean = 0
		self.m2 = 1
		self.count = 0

	def gae(self, actions, ep_done, rewards, values, next_val):
		advantages = []
		r_to_go = []
		gae = 0
		for i in reversed(range(actions.shape[0])):
			tderr = rewards[i] + ((1 - ep_done[i]) * self.gamma * next_val) - values[i]
			gae = (gae * self.lam * self.gamma * (1 - ep_done[i])) + tderr
			advantages.insert(0, gae)
			r_to_go.insert(0, gae + values[i])
			next_val = values[i]
		advantages = torch.stack(advantages)
		advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
		r_to_go = torch.stack(r_to_go)

		return advantages, r_to_go
	
	def get_actions(self, obs, hidden):
		with torch.no_grad():
			# obs has shape (num agents, observation)
			act_probs, hidden = self.shared_actor(torch.unsqueeze(obs, dim=0), hidden)
			distribution = Categorical(probs=act_probs)
			actions = distribution.sample()
			log_probs = distribution.log_prob(actions)

			return actions, log_probs, hidden
		
	def get_values(self, state, hidden):
		with torch.no_grad():
			# state has shape (num agents, state)
			values, hidden = self.shared_critic(torch.unsqueeze(state, dim=0), hidden)
			return values, hidden
	
	def collect_roll(self):
		with torch.no_grad():
			acts_hidden = torch.zeros(size=(self.shared_actor.num_layers, 2, self.shared_actor.hidden_dim))
			crit_hidden = torch.zeros(size=(self.shared_critic.num_layers, 2, self.shared_critic.hidden_dim))
			r_count = 0
			r_shaped = 0
			r_sparse = 0
			for o in range(self.batch_size):
				observations = []
				log_probs = []
				actions =  []
				ep_done =  []
				rewards =  []
				values =  []
				actor_hidden = []
				critic_hidden = []
				states = []
				advantages = []
				r_to_go = []

				# Keeping chunk length and rollout length the same for simplicity right now
				for j in range(self.T):				
					
					acts, log_ps, acts_hidden = self.get_actions(self.obs, acts_hidden)

					state = self.state_from_obs()
					vals , crit_hidden = self.get_values(state, crit_hidden)
					a = acts.flatten().tolist()
					obs_new, reward, self.done, info = self.env.step(a)

					rewardsMod = torch.tensor([0,0]) #reward + sum(info["shaped_r_by_agent"]) # in testing shaped rewards dont show up in returned reward but i need them for training
					
					if self.credit_type == "decay":
						rewardsMod = rewardsMod + reward + sum(info["shaped_r_by_agent"])
						if self.agent_idx:
							rewardsMod += (torch.tensor(list(reversed(info["shaped_r_by_agent"]))) + torch.tensor(list(reversed(info["sparse_r_by_agent"])))) * max(0.05, 1 * ((1 - self.step / self.num_steps)))
						else:
							rewardsMod += (torch.tensor(info["shaped_r_by_agent"]) + torch.tensor(info["sparse_r_by_agent"])) * max(0.05, 1 * (1 - (self.step / self.num_steps)))
					elif self.credit_type == "split":
						rewardsMod = rewardsMod + reward + sum(info["shaped_r_by_agent"])
						if self.agent_idx:
							rewardsMod += (torch.tensor(list(reversed(info["shaped_r_by_agent"]))) + torch.tensor(list(reversed(info["sparse_r_by_agent"]))))
						else:
							rewardsMod += (torch.tensor(info["shaped_r_by_agent"]) + torch.tensor(info["sparse_r_by_agent"]))
					elif self.credit_type == "assignment":
						if self.agent_idx:
							rewardsMod += (torch.tensor(list(reversed(info["shaped_r_by_agent"]))) + torch.tensor(list(reversed(info["sparse_r_by_agent"]))))
						else:
							rewardsMod += (torch.tensor(info["shaped_r_by_agent"]) + torch.tensor(info["sparse_r_by_agent"]))
					else:
						rewardsMod = rewardsMod + reward + sum(info["shaped_r_by_agent"])

					r_count += reward + sum(info["shaped_r_by_agent"])
					r_sparse += (sum(info["sparse_r_by_agent"]))
					r_shaped += (sum(info["shaped_r_by_agent"]))

					observations.append(self.obs)
					log_probs.append(log_ps.flatten())
					actions.append(acts.flatten())
					ep_done.append(self.done)
					rewards.append(rewardsMod)
					values.append(vals.flatten())
					actor_hidden.append(acts_hidden)
					critic_hidden.append(crit_hidden)
					states.append(state)

					self.obs = torch.tensor(np.array(obs_new["both_agent_obs"]), dtype=torch.float32)

					self.record_metrics(info)

					if self.done:
						# self.print_metrics(info)
						torch.manual_seed(self.ep_count)
						np.random.seed(self.ep_count)
						torch.cuda.manual_seed(self.ep_count)
						random.seed(self.ep_count)
						self.reset_env()

						acts_hidden = torch.zeros(size=(self.shared_actor.num_layers, 2, self.shared_actor.hidden_dim))
						crit_hidden = torch.zeros(size=(self.shared_critic.num_layers, 2, self.shared_critic.hidden_dim))
				
				ep_done = torch.tensor(ep_done, dtype=torch.float32)
				critic_hidden = torch.stack(critic_hidden)
				actor_hidden = torch.stack(actor_hidden)
				values = torch.stack(values)
				rewards = torch.stack(rewards)
				actions = torch.stack(actions)
				log_probs = torch.stack(log_probs)
				observations = torch.stack(observations)
				states = torch.stack(states)

				next_val, _ = self.shared_critic(self.state_from_obs().unsqueeze(0), critic_hidden[-1])
				advantages, r_to_go = self.gae(actions, ep_done, rewards, values, next_val.squeeze())

				for r in range(0, self.T, self.chunk_len):
					self.buff.insert(observations[r:r+100], log_probs[r:r+100], actions[r:r+100], ep_done[r:r+100], rewards[r:r+100], 
					  	values[r:r+100], advantages[r:r+100], r_to_go[r:r+100], actor_hidden[r:r+100], critic_hidden[r:r+100], states[r:r+100])

			print("step: " + str(self.step), end= " -- ")
			print("total: " + str(r_count), end=" -- ")
			print("sparse: " + str(r_sparse), end=" -- ")
			print("shaped: " +str(r_shaped))

	def state_from_obs(self):
		# fully observal for overcooked ai
		# [[player i features, player j features, player i dist to other player, player i position]
		# [player j features, player i features, player j dist to other player, player j position]]
		# so i should just need to append other player position to have everything for this 2 agent env im using
		# since obs is state in overcooked ai, add one hot encode so we know which agent we are getting a value for
		one_hot = torch.eye(self.num_agents)
		base = torch.cat((self.obs[0], self.obs[1][-2:]), dim=0)
		base = torch.stack([base, base])
		final = torch.cat((base, one_hot), dim=1)
		return final
	
	def update_r_to_go_norm(self, x):
		mean = x.mean()
		var = x.var(unbiased=True)

		diff = mean - self.mean
		total = x.shape[0] + self.count
		self.mean += (diff * x.shape[0] / total)
		
		m2_b = var * (x.shape[0] - 1)
		self.m2 += m2_b + diff**2 * ((self.count * x.shape[0]) / total)
		self.count = total

	def normalize_values(self, x):
		std = math.sqrt(self.m2 / (self.count - 1))
		return (x - self.mean) / std
	
	def unnormalize_values(self, x):
		std = math.sqrt(self.m2 / (self.count - 1))
		return (x * std) + self.mean

	def update_agent(self):
		for i in range(self.epoch):
			minibatch = self.buff.sample()

			chunk__actor_losses = torch.zeros((minibatch[0][0].shape[0], 1))
			chunk__critic_losses = torch.zeros((minibatch[0][0].shape[0], 1))

			# [[observations, old_log_probs, actions, ep_done, rewards, values, advantages, r_to_go, act_hid, crit_hid, states]] ordering
			for j in range(len(minibatch)):
				chunk = minibatch[j]
				observations, old_log_probs, actions, ep_done, rewards, values_old, advantages, r_to_go, act_hid, crit_hid, states = chunk
				act_probs, _ = self.shared_actor(observations, act_hid[0])
				dists = Categorical(probs=act_probs)
				log_probs = dists.log_prob(actions)
				entropy = dists.entropy()

				values, _ = self.shared_critic(states, crit_hid[0])
				values = values.squeeze(2)

				ratio = torch.exp(log_probs - old_log_probs)
				part1 = ratio * advantages
				part2 = torch.clip(ratio, 1 - self.actor_clip, 1 + self.actor_clip) * advantages
				chunk__actor_losses[j] -= (torch.min(part1, part2)).mean() + self.sigma * entropy.mean()

				self.update_r_to_go_norm(r_to_go)
				r_to_go = self.normalize_values(r_to_go)
				part3 = F.mse_loss(values, r_to_go.detach())
				part4 = (torch.clip(values, values_old - self.critic_clip, values_old + self.critic_clip) - r_to_go) ** 2
				chunk__critic_losses[j] += 0.5 * torch.max(part3, part4).mean()

			self.opt1.zero_grad()
			chunk__actor_losses.mean().backward()
			self.opt1.step()

			self.opt2.zero_grad()
			chunk__critic_losses.mean().backward()
			self.opt2.step()

	def train_loop(self):
		self.step = 0
		torch.manual_seed(0)
		np.random.seed(0)
		torch.cuda.manual_seed(0)
		random.seed(0)
		self.reset_env()
		while self.step < self.num_steps:
			self.collect_roll()
			self.update_agent()
			self.step += 1

	def reset_env(self):
		reset = self.env.reset()
		self.agent_idx = self.env.agent_idx
		self.obs = torch.tensor(np.array(reset["both_agent_obs"]), dtype=torch.float32)
		self.done = False
		self.ep_count += 1
		self.ep_metrics["sparse_1"].append(0)
		self.ep_metrics["sparse_2"].append(0)
		self.ep_metrics["shaped_1"].append(0)
		self.ep_metrics["shaped_2"].append(0)
		self.ep_metrics["sparse"].append(0)
		self.ep_metrics["shaped"].append(0)

	def record_metrics(self, info):
		if self.agent_idx:
			self.ep_metrics["sparse_1"][self.ep_count] += info["sparse_r_by_agent"][1]
			self.ep_metrics["shaped_1"][self.ep_count] += info["shaped_r_by_agent"][1]
			self.ep_metrics["sparse_2"][self.ep_count] += info["sparse_r_by_agent"][0]
			self.ep_metrics["shaped_2"][self.ep_count] += info["shaped_r_by_agent"][0]
			self.ep_metrics["shaped"][self.ep_count] += (info["shaped_r_by_agent"][0] + info["shaped_r_by_agent"][1])
			self.ep_metrics["sparse"][self.ep_count] += (info["sparse_r_by_agent"][0] + info["sparse_r_by_agent"][1])
		else:
			self.ep_metrics["sparse_1"][self.ep_count] += info["sparse_r_by_agent"][0]
			self.ep_metrics["shaped_1"][self.ep_count] += info["shaped_r_by_agent"][0]
			self.ep_metrics["sparse_2"][self.ep_count] += info["sparse_r_by_agent"][1]
			self.ep_metrics["shaped_2"][self.ep_count] += info["shaped_r_by_agent"][1]
			self.ep_metrics["shaped"][self.ep_count] += (info["shaped_r_by_agent"][0] + info["shaped_r_by_agent"][1])
			self.ep_metrics["sparse"][self.ep_count] += (info["sparse_r_by_agent"][0] + info["sparse_r_by_agent"][1])

	def print_metrics(self, info):
		print("Ep {0}".format(self.ep_count), end=" ")
		print("shaped reward: {0} -- ".format(self.ep_metrics["shaped"][self.ep_count]), end=" ")
		print("sparse reward: {0} -- ".format(self.ep_metrics["sparse"][self.ep_count]), end=" ")
		print("number of soups made: {0}".format(sum(info["episode"]["ep_game_stats"]["cumulative_sparse_rewards_by_agent"]) / 20))

	def run(self, env):
		self.env = env
		self.reset_env()
		soups = 0
		done = False
		with torch.no_grad():
			acts_hidden = torch.zeros(size=(self.shared_actor.num_layers, 2, self.shared_actor.hidden_dim))
			while not done:
				acts, log_ps, acts_hidden = self.get_actions(self.obs, acts_hidden)
				a = acts.flatten().tolist()
				obs_new, reward, done, info = self.env.step(a)
				self.obs = torch.tensor(np.array(obs_new["both_agent_obs"]), dtype=torch.float32)
				soups += reward / 20
		return soups
	
	def save(self, path):
		torch.save({
			"critics": self.shared_critic.state_dict(),
			"actor": self.shared_actor.state_dict(),
		}, path)

	def load(self, path):
		checkpoint = torch.load(path)
		self.shared_critic.load_state_dict(checkpoint["critics"])
		self.shared_actor.load_state_dict(checkpoint["actor"])

