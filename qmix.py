
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import random
import matplotlib.pyplot as plt
from collections import deque
import random
from copy import deepcopy

# based off this paper https://arxiv.org/abs/1803.11485

class Agent(nn.Module):
	def __init__(self, observation=96, action=6, hidden=64, num_layers=1):
		super(Agent, self).__init__()
		self.lay1 = nn.Linear(observation + action, hidden)
		self.rel1 = nn.ReLU()
		self.gru = nn.GRU(hidden, hidden, batch_first=True)
		self.rel2 = nn.ReLU()
		self.lay2 = nn.Linear(hidden, action)

	def forward(self, obs, last_act, hidden):
		x = self.lay1(torch.cat([obs, last_act], dim=-1))
		x = self.rel1(x)
		x, h = self.gru(x, hidden)
		x = self.rel2(x)
		x = self.lay2(x)
		return x, h
	
class HyperNet(nn.Module):
	def __init__(self, state, out):
		super(HyperNet, self).__init__()
		self.lay1 = nn.Linear(state, out)

	def forward(self, state):
		x = self.lay1(state)
		return torch.abs(x)
	
class Mixing(nn.Module):
	def __init__(self, state=192, num_agents=2, hidden_dim=32):
		super(Mixing, self).__init__()
		self.num_agents = num_agents
		self.w1 = HyperNet(state, num_agents * hidden_dim)
		self.b1 = HyperNet(state, hidden_dim)
		self.elu = nn.ELU()
		self.w2 = HyperNet(state, hidden_dim)
		self.b2 = nn.Sequential(
			nn.Linear(state, hidden_dim),
			nn.ReLU(),
			nn.Linear(hidden_dim, 1)
		)

	def forward(self, state, Qs):
		w = self.w1(state).view(Qs.shape[0], self.num_agents, -1)
		b = self.b1(state).view(Qs.shape[0], 1, -1)

		x = torch.bmm(Qs.view(Qs.shape[0], 1, -1), w)
		x = x + b
		x = self.elu(x)

		w = self.w2(state).view(Qs.shape[0], -1, 1)
		b = self.b2(state).view(Qs.shape[0], 1, 1)

		x = torch.bmm(x, w)
		x = x + b

		return x.view(Qs.shape[0], 1)
	
class QMIX:
	def __init__(self, env, lr=0.0005, alpha=0.99, num_eps=10000, buff_len=5000, batch_size=32, buff_init=500, gamma=0.99, anneal_steps_num=50000, anneal_min=0.05, target_update_rate=200):
		self.buff_len = buff_len
		self.batch_size = batch_size
		self.gamma = gamma
		self.buff_init = buff_init
		self.num_agents = 2
		self.action_dim = 6
		self.num_eps = num_eps
		self.anneal_rate = (1 - anneal_min) / anneal_steps_num
		self.anneal_min = anneal_min
		self.lr = lr
		self.alpha = alpha
		self.env = env

		self.targ_update = target_update_rate

		self.agent_hidden = 64
		self.num_lays = 1

		# one hot encode agent id like paper does for shared agent
		self.shared_agent = Agent(observation=96 + 2, hidden=self.agent_hidden, num_layers=self.num_lays)
		self.mix = Mixing()

		self.agent_targ = deepcopy(self.shared_agent)
		self.mix_targ = deepcopy(self.mix)

		self.opt1 = torch.optim.RMSprop(self.shared_agent.parameters(), lr=lr, alpha=alpha)
		self.opt2 = torch.optim.RMSprop(self.mix.parameters(), lr=lr, alpha=alpha)

		self.buff = deque(maxlen=buff_len)

		self.ep_metrics = {
			"sparse_1": [],
			"sparse_2": [],
			"shaped_1": [],
			"shaped_2": [],
			"shaped": [],
			"sparse": []
		}

		self.track_q = [0]
		self.min_q = [0]
		self.max_q = [0]
		self.track_yt_targ = [0]
		self.min_yt_targ = [0]
		self.max_yt_targ = [0]

	def roll_out_ep(self, ep_num, epsilon, anneal=True):
		ep = {
			"obs": [],
			"next_obs": [],
			"actions": [],
			"last_actions": [],
			"rewards": [],
			"shaped": [],
			"done": []
		}

		with torch.no_grad():
			torch.manual_seed(ep_num)
			np.random.seed(ep_num)
			torch.cuda.manual_seed(ep_num)
			random.seed(ep_num)

			self.ep_metrics["sparse_1"].append(0)
			self.ep_metrics["sparse_2"].append(0)
			self.ep_metrics["shaped_1"].append(0)
			self.ep_metrics["shaped_2"].append(0)
			self.ep_metrics["sparse"].append(0)
			self.ep_metrics["shaped"].append(0)

			reset = self.env.reset()
			agent_idx = reset["other_agent_env_idx"]
			obs = torch.tensor(np.array(reset["both_agent_obs"]), dtype=torch.float32)
			done = False
			last_action = torch.tensor([0,0])

			# joint observation == state in overcooked ai
			while not done:
				actions = []
				hidden = torch.zeros(size=(self.num_agents,self.num_lays,self.agent_hidden))
				if random.random() > epsilon:
					for i in range(self.num_agents):
						agent_obs = torch.cat((obs[i], F.one_hot(torch.tensor(i), num_classes=self.num_agents))).unsqueeze(0)
						acts, hidden[i] = self.shared_agent(agent_obs, F.one_hot(last_action[i], self.action_dim).unsqueeze(0), hidden[i])
						actions.append(torch.argmax(acts).item())
				else:
					for i in range(self.num_agents):
						agent_obs = torch.cat((obs[i], F.one_hot(torch.tensor(i), num_classes=self.num_agents))).unsqueeze(0)
						acts, hidden[i] = self.shared_agent(agent_obs, F.one_hot(last_action[i], self.action_dim).unsqueeze(0), hidden[i])
						actions.append(random.randint(0, self.action_dim - 1))

				if anneal:
					epsilon = max(epsilon - self.anneal_rate, self.anneal_min)

				obs_new, reward, done, info = self.env.step(actions)
				ep["obs"].append(obs)
				obs = torch.tensor(np.array(obs_new["both_agent_obs"]), dtype=torch.float32)
				ep["next_obs"].append(obs)
				ep["actions"].append(torch.tensor(actions))
				ep["last_actions"].append(last_action)
				ep["rewards"].append(reward)
				ep["done"].append(done)

				shaped_r = []
				if agent_idx:
					shaped_r.append(info["sparse_r_by_agent"][1])
					shaped_r.append(info["sparse_r_by_agent"][0])
					self.ep_metrics["sparse_1"][ep_num] += info["sparse_r_by_agent"][1]
					self.ep_metrics["shaped_1"][ep_num] += info["shaped_r_by_agent"][1]
					self.ep_metrics["sparse_2"][ep_num] += info["sparse_r_by_agent"][0]
					self.ep_metrics["shaped_2"][ep_num] += info["shaped_r_by_agent"][0]
					self.ep_metrics["shaped"][ep_num] += (info["shaped_r_by_agent"][0] + info["shaped_r_by_agent"][1])
					self.ep_metrics["sparse"][ep_num] += (info["sparse_r_by_agent"][0] + info["sparse_r_by_agent"][1])
				else:
					shaped_r.append(info["sparse_r_by_agent"][0])
					shaped_r.append(info["sparse_r_by_agent"][1])
					self.ep_metrics["sparse_1"][ep_num] += info["sparse_r_by_agent"][0]
					self.ep_metrics["shaped_1"][ep_num] += info["shaped_r_by_agent"][0]
					self.ep_metrics["sparse_2"][ep_num] += info["sparse_r_by_agent"][1]
					self.ep_metrics["shaped_2"][ep_num] += info["shaped_r_by_agent"][1]
					self.ep_metrics["shaped"][ep_num] += (info["shaped_r_by_agent"][0] + info["shaped_r_by_agent"][1])
					self.ep_metrics["sparse"][ep_num] += (info["sparse_r_by_agent"][0] + info["sparse_r_by_agent"][1])
				
				ep["shaped"].append(torch.tensor(shaped_r))
				last_action = torch.tensor(actions)
			
			print("Ep {0}".format(ep_num + 1), end=" ")
			print("shaped r: {0} -- ".format(self.ep_metrics["shaped"][ep_num]), end=" ")
			print("sparse r: {0} -- ".format(self.ep_metrics["sparse"][ep_num]), end=" ")
			print("num soups: {0} -- ".format(sum(info["episode"]["ep_game_stats"]["cumulative_sparse_rewards_by_agent"]) / 20), end=" ")
			print("shaped: {0} -- ".format(sum(self.ep_metrics["shaped"][-50:-1]) / 50), end=" ")
			print("qt mov: {0} -- ".format(sum(self.track_q[-50:-1]) / 50), end=" ")
			print("qt min: {0} -- ".format(sum(self.min_q[-50:-1]) / 50), end=" ")
			print("qt max: {0}".format(sum(self.max_q[-50:-1]) / 50), end=" ")
			print("yt targ mov: {0} -- ".format(sum(self.track_yt_targ[-50:-1]) / 50), end=" ")
			print("yt targ min: {0} -- ".format(sum(self.min_yt_targ[-50:-1]) / 50), end=" ")
			print("yt targ max: {0}".format(sum(self.max_yt_targ[-50:-1]) / 50))

		ep = {
			"obs": torch.stack(ep["obs"]),
			"next_obs": torch.stack(ep["next_obs"]),
			"actions": torch.stack(ep["actions"]),
			"last_actions": torch.stack(ep["last_actions"]),
			"rewards": torch.tensor(ep["rewards"]),
			"shaped": torch.stack(ep["shaped"]),
			"done": torch.tensor(ep["done"], dtype=torch.float32)
		}

		return ep, epsilon

	def update_qmix(self):
		batch = random.sample(self.buff, self.batch_size)

		# Not an efficent implementation. should be batched and is recomputing a lot of stuff. 
		# Good enough for initial testing but needs to be fixed before serious use
		Q_tot = torch.zeros(size=(self.batch_size, batch[0]["obs"].shape[0]))
		for j in range(len(batch)):
			ep = batch[j]
			hidden = torch.zeros(size=(2, self.num_lays, self.agent_hidden))
			Qs = torch.zeros(size=(batch[0]["obs"].shape[0], 2, 1))
			for i in range(self.num_agents):
				idxs = torch.zeros(size=(ep["obs"].shape[0], 1), dtype=torch.int64).flatten() + i
				agent_one_hot = F.one_hot(idxs, num_classes=self.num_agents)
				agent_obs = ep["obs"][:, i, :]
				agent_obs_full = torch.cat((agent_obs, agent_one_hot), dim=1)
				last_acts = F.one_hot(ep["last_actions"][:,i], self.action_dim)
				agent_Qs, hidden[i] = self.shared_agent(agent_obs_full, last_acts, hidden[i])
				Qs[:,i,:] = torch.gather(agent_Qs, dim=1, index=ep["actions"][:,i].view(ep["obs"].shape[0], 1))
				# full observable mdp so joint observation = state
			state = ep["obs"].view((ep["obs"].shape[0], -1))
			Q_tot[j] = self.mix(state, Qs).flatten()

		self.track_q.append(Q_tot.mean())
		self.min_q.append(Q_tot.min())
		self.max_q.append(Q_tot.max())

		# Not an efficent implementation. should be batched and is recomputing a lot of stuff. 
		# Good enough for initial testing but needs to be fixed before serious use
		y_tot = torch.zeros(size=(self.batch_size, batch[0]["obs"].shape[0]))
		Q_tot_targ = torch.zeros(size=(self.batch_size, batch[0]["obs"].shape[0]))
		with torch.no_grad():
			for j in range(len(batch)):
				ep = batch[j]
				hidden = torch.zeros(size=(2, self.num_lays, self.agent_hidden))
				Qs_targ = torch.zeros(size=(batch[0]["obs"].shape[0], 2, 1))
				for i in range(self.num_agents):
					idxs = torch.zeros(size=(ep["obs"].shape[0], 1), dtype=torch.int64).flatten() + i
					agent_one_hot = F.one_hot(idxs, num_classes=self.num_agents)
					agent_obs = ep["obs"][:, i, :]
					agent_obs_full = torch.cat((agent_obs, agent_one_hot), dim=1)
					last_acts = F.one_hot(ep["last_actions"][:,i], self.action_dim)
					agent_Qs, hidden[i] = self.agent_targ(agent_obs_full, last_acts, hidden[i])
					max_actions = torch.argmax(agent_Qs, dim=1, keepdim=True)
					Qs_targ[:,i,:] = torch.gather(agent_Qs, dim=1, index=max_actions)
					# full observable mdp so joint observation = state
				state = ep["obs"].view((ep["obs"].shape[0], -1))
				Q_tot_targ[j] = self.mix_targ(state, Qs_targ).flatten()
				y_tot[j] = ep["rewards"] + torch.sum(ep["shaped"], dim=1) + self.gamma * Q_tot_targ[j] * (1 - ep["done"])

		self.track_yt_targ.append(y_tot.mean())
		self.min_yt_targ.append(y_tot.min())
		self.max_yt_targ.append(y_tot.max())

		self.opt1.zero_grad()
		self.opt2.zero_grad()
		loss = F.mse_loss(Q_tot, y_tot)
		loss.backward()
		self.opt1.step()
		self.opt2.step()

	def train_loop(self):
		ep_count = 0
		epsilon = 1
		# init buffer
		for i in range(self.buff_init):
			ep, epsilon = self.roll_out_ep(ep_count, epsilon, anneal=False)
			self.buff.append(ep)
			ep_count += 1
		while ep_count <= self.num_eps:
			self.update_qmix()
			ep, epsilon = self.roll_out_ep(ep_count, epsilon)
			self.buff.append(ep)
			ep_count += 1
			if ep_count % self.targ_update == 0:
				self.agent_targ = deepcopy(self.shared_agent)
				self.mix_targ = deepcopy(self.mix)

