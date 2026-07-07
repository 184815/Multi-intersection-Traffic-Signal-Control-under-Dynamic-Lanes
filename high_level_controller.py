"""
high_level_controller.py
高层控制器 - 12个可变车道智能体（标准QMIX，优化版）

"""

import logging
import random

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from common_utils import set_random_seeds
from networks import LocalTemporalActorNetwork, QMixerNetwork
from replay_buffers import QMIXReplayBuffer

logger = logging.getLogger(__name__)


class StandardQMIXHighLevelController:
    """
    标准QMIX高层控制器 - 12个可变车道智能体（优化版）

    """

    def __init__(self, num_agents=12, local_state_dim=50, global_state_dim=412, seq_len=50, seed=42):
        set_random_seeds(seed)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_agents = num_agents
        self.local_state_dim = local_state_dim
        self.global_state_dim = global_state_dim
        self.seq_len = seq_len

        self.lane_agent_ids = [
            "J2_N", "J3_N", "J4_N",
            "J8_W", "J15_W", "J22_W",
            "J12_S", "J19_S", "J26_S",
            "J30_E", "J31_E", "J32_E"
        ]

        # Actor网络
        self.actor = LocalTemporalActorNetwork(
            local_state_dim=local_state_dim,
            seq_len=seq_len,
            hidden_dim=128
        ).to(self.device)

        self.target_actor = LocalTemporalActorNetwork(
            local_state_dim=local_state_dim,
            seq_len=seq_len,
            hidden_dim=128
        ).to(self.device)
        self.target_actor.load_state_dict(self.actor.state_dict())

        # Mixer网络
        self.mixer = QMixerNetwork(
            num_agents=num_agents,
            state_dim=global_state_dim,
            embed_dim=64
        ).to(self.device)

        self.target_mixer = QMixerNetwork(
            num_agents=num_agents,
            state_dim=global_state_dim,
            embed_dim=64
        ).to(self.device)
        self.target_mixer.load_state_dict(self.mixer.state_dict())

        # 经验回放
        self.memory = QMIXReplayBuffer(
            capacity=50000,
            alpha=0.6,
            beta_start=0.4,
            beta_frames=100000
        )

        # 学习率
        self.initial_lr = 0.001
        self.lr_decay_power = 0.9
        self.min_lr = 1e-8
        self.current_lr = self.initial_lr
        self.cumulative_update_steps = 0

        # 动态更新间隔
        self.base_update_interval = 20
        self.update_interval_growth = 0.1
        self.max_update_interval = 500
        self.current_update_interval = self.base_update_interval

        self.optimizer = optim.Adam(
            list(self.actor.parameters()) + list(self.mixer.parameters()),
            lr=self.current_lr,
            weight_decay=1e-5
        )

        self.lr_history = []

        # 训练参数
        self.batch_size = 32
        self.gamma = 0.95
        self.tau = 0.002
        self.steps_done = 0

        # ========== 标准指数衰减探索率（移除周期性重置）==========
        self.epsilon = 0.8
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.95  # 每回合衰减系数
        self.epsilon_history = []

        # 动态车道切换控制
        self.last_switch_times = {lane_id: 0 for lane_id in self.lane_agent_ids}
        self.min_switch_interval = 1800
        self.change_counts = {lane_id: 0 for lane_id in self.lane_agent_ids}
        self.keep_same_counts = {lane_id: 0 for lane_id in self.lane_agent_ids}

        # Q值统计
        self.total_q_values = []
        self.individual_q_values = []
        self.team_rewards_history = []

        logger.info(f"标准QMIX高层控制器（优化版）初始化完成: {num_agents}个智能体")

    def _update_learning_rate(self):
        n = self.cumulative_update_steps + 1
        self.current_lr = self.initial_lr / (n ** self.lr_decay_power)
        self.current_lr = max(self.current_lr, self.min_lr)

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.current_lr

        self.lr_history.append(self.current_lr)

    def get_update_interval(self):
        interval = self.base_update_interval * (1 + self.update_interval_growth * len(self.epsilon_history))
        self.current_update_interval = min(int(interval), self.max_update_interval)
        return self.current_update_interval

    def select_actions(self, observations, current_time, env=None):
        """选择动作（批量处理）"""
        can_switch = []
        current_actions = []
        for idx, lane_agent_id in enumerate(self.lane_agent_ids):
            time_diff = current_time - self.last_switch_times[lane_agent_id]

            if env is not None:
                current_action = env.traffic_dynamic[lane_agent_id].current_state
            else:
                current_action = 0

            current_actions.append(current_action)
            can_switch.append(time_diff >= self.min_switch_interval)

        if random.random() < self.epsilon:
            new_actions = [random.randint(0, 1) for _ in range(self.num_agents)]
        else:
            # 批量处理所有智能体观测
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(np.array(observations)).to(self.device)
                q_values = self.actor(obs_tensor)
                new_actions = q_values.argmax(dim=1).cpu().numpy().tolist()

        final_actions = []
        for idx, (can_sw, new_action, current_action, lane_id) in enumerate(
                zip(can_switch, new_actions, current_actions, self.lane_agent_ids)
        ):
            if not can_sw:
                final_actions.append(current_action)
            elif new_action != current_action:
                if env is not None:
                    self.last_switch_times[lane_id] = current_time
                    self.change_counts[lane_id] += 1
                final_actions.append(new_action)
            else:
                self.last_switch_times[lane_id] = current_time
                self.keep_same_counts[lane_id] += 1
                final_actions.append(current_action)

        return final_actions

    def store_transition(self, local_obs, global_state, actions, team_reward,
                         next_local_obs, next_global_state, done):
        self.memory.push(local_obs, global_state, actions, team_reward,
                         next_local_obs, next_global_state, done)
        self.team_rewards_history.append(team_reward)

    def update(self):
        """更新网络"""
        if len(self.memory) < self.batch_size:
            return None

        self.cumulative_update_steps += 1
        self._update_learning_rate()

        batch, indices, weights = self.memory.sample(self.batch_size)
        weights = torch.FloatTensor(weights).to(self.device)

        # 解包batch
        local_obs_batch = [t[0] for t in batch]
        global_state_batch = [t[1] for t in batch]
        actions_batch = [t[2] for t in batch]
        team_rewards_batch = [t[3] for t in batch]
        next_local_obs_batch = [t[4] for t in batch]
        next_global_state_batch = [t[5] for t in batch]
        dones_batch = [t[6] for t in batch]

        batch_size = len(batch)

        # 转换为张量
        team_rewards = torch.FloatTensor(team_rewards_batch).unsqueeze(1).to(self.device)
        global_states = torch.FloatTensor(np.array(global_state_batch)).to(self.device)
        next_global_states = torch.FloatTensor(np.array(next_global_state_batch)).to(self.device)
        dones = torch.FloatTensor(dones_batch).unsqueeze(1).to(self.device)

        # ========== 批量处理所有智能体 ==========
        # 重组观测: (batch_size, num_agents, seq_len, state_dim)
        all_obs = []
        all_next_obs = []
        all_actions = []

        for b_idx in range(batch_size):
            for agent_idx in range(self.num_agents):
                all_obs.append(local_obs_batch[b_idx][agent_idx])
                all_next_obs.append(next_local_obs_batch[b_idx][agent_idx])
                all_actions.append(actions_batch[b_idx][agent_idx])

        # 一次性转换到GPU
        obs_tensor = torch.FloatTensor(np.array(all_obs)).to(self.device)
        next_obs_tensor = torch.FloatTensor(np.array(all_next_obs)).to(self.device)
        actions_tensor = torch.LongTensor(all_actions).to(self.device)

        # 一次前向传播
        current_q_all = self.actor(obs_tensor)
        current_q = current_q_all.gather(1, actions_tensor.unsqueeze(1))

        # 重组为 (batch_size, num_agents)
        current_q_values = current_q.view(batch_size, self.num_agents)

        # 通过mixer计算Q_tot
        current_q_tot = self.mixer(current_q_values, global_states)

        # 目标Q值
        with torch.no_grad():
            next_q_all = self.target_actor(next_obs_tensor)
            next_q = next_q_all.max(1)[0]
            next_q_values = next_q.view(batch_size, self.num_agents)
            next_q_tot = self.target_mixer(next_q_values, next_global_states)
            target_q_tot = team_rewards + (1 - dones) * self.gamma * next_q_tot

        # TD误差
        with torch.no_grad():
            td_error = torch.abs(current_q_tot - target_q_tot).detach().cpu().numpy()

        # Huber损失
        loss = F.huber_loss(current_q_tot, target_q_tot, reduction='none')
        weighted_loss = (loss * weights.unsqueeze(1)).mean()

        # 反向传播
        self.optimizer.zero_grad()
        weighted_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.actor.parameters()) + list(self.mixer.parameters()),
            1.0
        )
        self.optimizer.step()

        # 更新优先级
        self.memory.update_priorities(indices, td_error.flatten() + 1e-5)

        # 软更新目标网络
        for target_param, param in zip(self.target_actor.parameters(), self.actor.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        for target_param, param in zip(self.target_mixer.parameters(), self.mixer.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        self.steps_done += 1

        # 记录统计
        self.total_q_values.append(current_q_tot.mean().item())
        self.individual_q_values.append(current_q_values.mean().item())

        return {
            'loss': weighted_loss.item(),
            'avg_q_tot': current_q_tot.mean().item(),
            'avg_individual_q': current_q_values.mean().item(),
            'avg_team_reward': team_rewards.mean().item(),
            'lr': self.current_lr,
            'epsilon': self.epsilon,
            'cumulative_steps': self.cumulative_update_steps
        }

    def update_exploration_rate(self):
        """更新探索率（标准指数衰减，移除周期性重置）"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.epsilon_history.append(self.epsilon)
        return self.epsilon

    def reset(self):
        """重置控制器状态"""
        self.steps_done = 0
        self.last_switch_times = {lane_id: 0 for lane_id in self.lane_agent_ids}
        self.change_counts = {lane_id: 0 for lane_id in self.lane_agent_ids}
        self.keep_same_counts = {lane_id: 0 for lane_id in self.lane_agent_ids}

    def get_statistics(self):
        """获取统计信息"""
        if not self.total_q_values:
            return {}

        recent_total_q = self.total_q_values[-100:] if len(self.total_q_values) > 100 else self.total_q_values
        recent_individual_q = self.individual_q_values[-100:] if len(
            self.individual_q_values) > 100 else self.individual_q_values
        recent_team_rewards = self.team_rewards_history[-100:] if len(
            self.team_rewards_history) > 100 else self.team_rewards_history

        return {
            'avg_q_tot': np.mean(recent_total_q),
            'avg_individual_q': np.mean(recent_individual_q),
            'avg_team_reward': np.mean(recent_team_rewards) if recent_team_rewards else 0,
            'cumulative_update_steps': self.cumulative_update_steps,
            'current_lr': self.current_lr,
            'epsilon': self.epsilon
        }
