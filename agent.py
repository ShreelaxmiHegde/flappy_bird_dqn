import flappy_bird_gymnasium
import gymnasium as gym
from dqn import DQN
from experience_replay import ReplayMemory
import itertools
import yaml
import torch
import torch.nn as nn
import torch.optimizer as optim

if torch.backends.mps.is_available():
    device = "mps"
elif torch.backends.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

class Agent:
    def __init__(self, param_set):
        with open("parmas.yml", "r") as f:
            all_param_set = yaml.safe_load(f)
            params = all_param_set[param_set]

        self.alpha = params["alpha"]
        self.gamma = params["gamma"]
        self.epsilon_init = params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]
        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size = params["mini_batch_size"]
        self.network_sync_rate = params["network_sync_rate"]
        self.reward_threshold = params["reward_threshold"]

        self.loss_fn = nn.MSELoss()
        self.optimizer = None


    def run(self, is_training=True, render=False):
        env = gym.make("FlappyBird-v0", render_mode="human" if render else None)

        num_states = env.observation_space.shape[0] # input dim
        num_actions = env.action_space.n # output dim
        policy_dqn = DQN(num_states, num_actions).to(device)

        if is_training:
            memory = ReplayMemory(self.replay_memory_size)
            epsilon = self.epsilon_init

        for episode in itertools.count():
            state, _ = env.reset()
            state = torch.tensor(state, )
            episode_reward = 0
            terminated = False

            while not terminated:
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample() # explore
                else:
                    action = policy_dqn(state).argmax() # exploit

                next_state, reward, terminated, _, _ = env.step(action)

                if is_training:
                    memory.append(state, action, next_state, reward, terminated)

                state = next_state
                episode_reward += reward

            print(f"episode: {episode+1} with total reward = {episode_reward} & epsilon = {epsilon}")

            # epsilon decay
            epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)

        # env.close() - manually stop