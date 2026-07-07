"""
low_level_controller.py
低层控制器 - 25个信号灯智能体（车道级Q值分解，优化版）

Q(s, a) = Q_fixed(s_fixed, a) + Q_var(s_var, a, c) + Q_interact(s_fixed, c, a)

"""

import logging
import random

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from common_utils import set_random_seeds
from networks import LaneDecomposedActorNetwork
from replay_buffers import LaneDecomposedReplayBuffer

# 可选：混合精度训练
try:
    from torch.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False

logger = logging.getLogger(__name__)


class LaneDecomposedLowLevelController:
    """
    基于车道级Q值分解的低层MARL控制器
    """

    def __init__(self, num_agents=25, seed=42, use_amp=False):
        set_random_seeds(seed)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_agents = num_agents
        self.use_amp = use_amp and AMP_AVAILABLE and torch.cuda.is_available()

        self.fixed_dim = 48
        self.var_dim = 20
        self.config_dim = 2
        self.max_neighbors = 4

        self.actor = LaneDecomposedActorNetwork(
            fixed_dim=self.fixed_dim,
            var_dim=self.var_dim,
            config_dim=self.config_dim,
            max_neighbors=self.max_neighbors,
            fixed_hidden=128,
            var_hidden=64,
            interact_hidden=64
        ).to(self.device)

        self.target_actor = LaneDecomposedActorNetwork(
            fixed_dim=self.fixed_dim,
            var_dim=self.var_dim,
            config_dim=self.config_dim,
            max_neighbors=self.max_neighbors,
            fixed_hidden=128,
            var_hidden=64,
            interact_hidden=64
        ).to(self.device)
        self.target_actor.load_state_dict(self.actor.state_dict())

        # 经验回放
        self.memory = LaneDecomposedReplayBuffer(
            capacity=50000,
            alpha=0.6,
            beta_start=0.4,
            beta_frames=200000
        )

        # 学习率
        self.initial_lr = 0.01
        self.lr_decay_power = 0.6
        self.min_lr = 1e-7
        self.current_lr = self.initial_lr
        self.cumulative_update_steps = 0

        # 梯度步数
        self.base_gradient_steps = 1
        self.gradient_steps_growth = 0.05
        self.max_gradient_steps = 10
        self.current_gradient_steps = self.base_gradient_steps

        self.optimizer = optim.Adam(
            self.actor.parameters(),
            lr=self.current_lr,
            weight_decay=1e-5
        )

        # 混合精度训练
        if self.use_amp:
            self.scaler = GradScaler('cuda')
            logger.info("启用混合精度训练")

        self.lr_history = []

        # 训练参数（增大batch_size以提高GPU利用率）
        self.batch_size = 128
        self.gamma = 0.98
        self.tau = 0.005
        self.steps_done = 0

        # ========== 标准指数衰减探索率（移除周期性重置）==========
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.95  # 每回合衰减系数
        self.epsilon_history = []

        # Q值分量历史
        self.q_component_history = {
            'q_fixed': [],
            'q_var': [],
            'q_interact': [],
            'alpha_fixed': [],
            'alpha_var': [],
            'alpha_interact': []
        }

        logger.info(f"低层控制器（优化版）初始化完成: {num_agents}个智能体")
        logger.info(f"Batch size: {self.batch_size}, 混合精度: {self.use_amp}")

    def _update_learning_rate(self):
        n = self.cumulative_update_steps + 1
        self.current_lr = self.initial_lr / (n ** self.lr_decay_power)
        self.current_lr = max(self.current_lr, self.min_lr)

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.current_lr

        self.lr_history.append(self.current_lr)

    def get_gradient_steps(self):
        steps = self.base_gradient_steps + int(self.gradient_steps_growth * len(self.epsilon_history))
        self.current_gradient_steps = min(steps, self.max_gradient_steps)
        return self.current_gradient_steps

    def select_actions(self, observations):
        """选择动作（批量处理）"""
        if random.random() < self.epsilon:
            return [random.randint(0, 3) for _ in range(self.num_agents)]

        # 批量处理所有智能体观测
        with torch.no_grad():
            # 收集所有观测数据
            self_fixed_list = [obs['fixed_features'] for obs in observations]
            self_var_list = [obs['var_features'] for obs in observations]
            neighbor_fixed_list = [obs['neighbor_fixed_features'] for obs in observations]
            neighbor_var_list = [obs['neighbor_var_features'] for obs in observations]
            neighbor_mask_list = [obs['neighbor_mask'] for obs in observations]
            local_config_list = [obs['local_config'] for obs in observations]

            # 一次性转换到GPU
            self_fixed = torch.FloatTensor(np.array(self_fixed_list)).to(self.device)
            self_var = torch.FloatTensor(np.array(self_var_list)).to(self.device)
            neighbor_fixed = torch.FloatTensor(np.array(neighbor_fixed_list)).to(self.device)
            neighbor_var = torch.FloatTensor(np.array(neighbor_var_list)).to(self.device)
            neighbor_mask = torch.FloatTensor(np.array(neighbor_mask_list)).to(self.device)
            local_config = torch.FloatTensor(np.array(local_config_list)).to(self.device)

            # 一次前向传播
            q_values, _ = self.actor(
                self_fixed, self_var, neighbor_fixed, neighbor_var, neighbor_mask, local_config
            )
            actions = q_values.argmax(dim=1).cpu().numpy().tolist()

        return actions

    def store_transition(self, observations, actions, rewards, next_observations, done):
        """存储转换"""
        self.memory.push(observations, actions, rewards, next_observations, done)

    def update(self):
        """更新网络"""
        if len(self.memory) < self.batch_size:
            return None

        gradient_steps = self.get_gradient_steps()
        total_loss = 0
        last_info = None

        for _ in range(gradient_steps):
            self.cumulative_update_steps += 1
            self._update_learning_rate()

            info = self._single_update_step_optimized()
            if info:
                total_loss += info['loss']
                last_info = info

        if last_info:
            return {
                'loss': total_loss / gradient_steps,
                'avg_q': last_info['avg_q'],
                'lr': self.current_lr,
                'tau': last_info['tau'],
                'gradient_steps': gradient_steps,
                'cumulative_steps': self.cumulative_update_steps,
                'q_components': last_info.get('q_components', {})
            }
        return None

    def _single_update_step_optimized(self):
        """
        单步更新 - 批量并行处理所有智能体
        """
        batch, indices, weights = self.memory.sample(self.batch_size)

        obs_batch = [t[0] for t in batch]
        actions_batch = [t[1] for t in batch]
        rewards_batch = [t[2] for t in batch]
        next_obs_batch = [t[3] for t in batch]
        dones_batch = [t[4] for t in batch]

        batch_size = len(batch)
        total_samples = batch_size * self.num_agents

        # ========== 一次性收集所有数据 ==========
        all_self_fixed = []
        all_self_var = []
        all_neighbor_fixed = []
        all_neighbor_var = []
        all_neighbor_mask = []
        all_local_config = []
        all_actions = []
        all_rewards = []
        all_next_self_fixed = []
        all_next_self_var = []
        all_next_neighbor_fixed = []
        all_next_neighbor_var = []
        all_next_neighbor_mask = []
        all_next_local_config = []
        all_dones = []

        for b_idx in range(batch_size):
            for agent_idx in range(self.num_agents):
                obs = obs_batch[b_idx][agent_idx]
                next_obs = next_obs_batch[b_idx][agent_idx]

                all_self_fixed.append(obs['fixed_features'])
                all_self_var.append(obs['var_features'])
                all_neighbor_fixed.append(obs['neighbor_fixed_features'])
                all_neighbor_var.append(obs['neighbor_var_features'])
                all_neighbor_mask.append(obs['neighbor_mask'])
                all_local_config.append(obs['local_config'])
                all_actions.append(actions_batch[b_idx][agent_idx])
                all_rewards.append(rewards_batch[b_idx][agent_idx])

                all_next_self_fixed.append(next_obs['fixed_features'])
                all_next_self_var.append(next_obs['var_features'])
                all_next_neighbor_fixed.append(next_obs['neighbor_fixed_features'])
                all_next_neighbor_var.append(next_obs['neighbor_var_features'])
                all_next_neighbor_mask.append(next_obs['neighbor_mask'])
                all_next_local_config.append(next_obs['local_config'])
                all_dones.append(dones_batch[b_idx])

        # ========== 一次性转换为张量并移到GPU ==========
        self_fixed = torch.FloatTensor(np.array(all_self_fixed)).to(self.device)
        self_var = torch.FloatTensor(np.array(all_self_var)).to(self.device)
        neighbor_fixed = torch.FloatTensor(np.array(all_neighbor_fixed)).to(self.device)
        neighbor_var = torch.FloatTensor(np.array(all_neighbor_var)).to(self.device)
        neighbor_mask = torch.FloatTensor(np.array(all_neighbor_mask)).to(self.device)
        local_config = torch.FloatTensor(np.array(all_local_config)).to(self.device)
        actions = torch.LongTensor(all_actions).to(self.device)
        rewards = torch.FloatTensor(all_rewards).to(self.device)

        next_self_fixed = torch.FloatTensor(np.array(all_next_self_fixed)).to(self.device)
        next_self_var = torch.FloatTensor(np.array(all_next_self_var)).to(self.device)
        next_neighbor_fixed = torch.FloatTensor(np.array(all_next_neighbor_fixed)).to(self.device)
        next_neighbor_var = torch.FloatTensor(np.array(all_next_neighbor_var)).to(self.device)
        next_neighbor_mask = torch.FloatTensor(np.array(all_next_neighbor_mask)).to(self.device)
        next_local_config = torch.FloatTensor(np.array(all_next_local_config)).to(self.device)
        dones = torch.FloatTensor(all_dones).to(self.device)

        # 扩展weights到所有智能体
        weights_tensor = torch.FloatTensor(weights).to(self.device)
        weights_expanded = weights_tensor.repeat_interleave(self.num_agents)

        # ========== 一次前向传播处理所有数据 ==========
        if self.use_amp:
            with autocast('cuda'):
                current_q_values, q_components = self.actor(
                    self_fixed, self_var, neighbor_fixed, neighbor_var, neighbor_mask, local_config
                )
                current_q = current_q_values.gather(1, actions.unsqueeze(1))

                with torch.no_grad():
                    next_q_values, _ = self.target_actor(
                        next_self_fixed, next_self_var, next_neighbor_fixed,
                        next_neighbor_var, next_neighbor_mask, next_local_config
                    )
                    next_q = next_q_values.max(1)[0].unsqueeze(1)
                    target_q = rewards.unsqueeze(1) + (1 - dones.unsqueeze(1)) * self.gamma * next_q

                loss = F.huber_loss(current_q, target_q, reduction='none')
                weighted_loss = (loss.squeeze() * weights_expanded).mean()

            self.optimizer.zero_grad()
            self.scaler.scale(weighted_loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            current_q_values, q_components = self.actor(
                self_fixed, self_var, neighbor_fixed, neighbor_var, neighbor_mask, local_config
            )
            current_q = current_q_values.gather(1, actions.unsqueeze(1))

            with torch.no_grad():
                next_q_values, _ = self.target_actor(
                    next_self_fixed, next_self_var, next_neighbor_fixed,
                    next_neighbor_var, next_neighbor_mask, next_local_config
                )
                next_q = next_q_values.max(1)[0].unsqueeze(1)
                target_q = rewards.unsqueeze(1) + (1 - dones.unsqueeze(1)) * self.gamma * next_q

            loss = F.huber_loss(current_q, target_q, reduction='none')
            weighted_loss = (loss.squeeze() * weights_expanded).mean()

            self.optimizer.zero_grad()
            weighted_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.optimizer.step()

        # ========== 更新优先级 ==========
        with torch.no_grad():
            td_error = torch.abs(current_q - target_q).detach()
            # 重组为 (batch_size, num_agents) 然后取平均
            td_error_reshaped = td_error.view(batch_size, self.num_agents).mean(dim=1)

        self.memory.update_priorities(indices, td_error_reshaped.cpu().numpy() + 1e-5)

        # ========== 软更新目标网络 ==========
        for target_param, param in zip(self.target_actor.parameters(), self.actor.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        self.steps_done += 1

        # ========== 记录Q值分量 ==========
        q_components_mean = {
            'q_fixed': q_components['q_fixed'].mean().item(),
            'q_var': q_components['q_var'].mean().item(),
            'q_interact': q_components['q_interact'].mean().item()
        }

        for key in q_components_mean:
            self.q_component_history[key].append(q_components_mean[key])

        self.q_component_history['alpha_fixed'].append(q_components['alpha_fixed'])
        self.q_component_history['alpha_var'].append(q_components['alpha_var'])
        self.q_component_history['alpha_interact'].append(q_components['alpha_interact'])

        return {
            'loss': weighted_loss.item(),
            'avg_q': current_q.mean().item(),
            'lr': self.current_lr,
            'tau': self.tau,
            'q_components': q_components_mean
        }

    def update_exploration_rate(self):
        """更新探索率（标准指数衰减，移除周期性重置）"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.epsilon_history.append(self.epsilon)
        return self.epsilon

    def reset(self):
        """重置控制器状态"""
        self.steps_done = 0

    def get_statistics(self):
        """获取统计信息"""
        stats = {
            'cumulative_update_steps': self.cumulative_update_steps,
            'current_lr': self.current_lr,
            'current_gradient_steps': self.current_gradient_steps,
            'epsilon': self.epsilon
        }

        for key in ['q_fixed', 'q_var', 'q_interact']:
            if self.q_component_history[key]:
                recent = self.q_component_history[key][-100:]
                stats[f'avg_{key}'] = np.mean(recent)
                stats[f'std_{key}'] = np.std(recent)

        stats['alpha_fixed'] = self.actor.alpha_fixed.item()
        stats['alpha_var'] = self.actor.alpha_var.item()
        stats['alpha_interact'] = self.actor.alpha_interact.item()

        return stats

    def get_q_decomposition_analysis(self):
        """获取Q值分解分析"""
        if not self.q_component_history['q_fixed']:
            return {}

        analysis = {}
        for key in ['q_fixed', 'q_var', 'q_interact']:
            values = self.q_component_history[key]
            if values:
                analysis[key] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'recent_mean': np.mean(values[-100:]) if len(values) > 100 else np.mean(values)
                }

        total_q = (analysis.get('q_fixed', {}).get('mean', 0) * self.actor.alpha_fixed.item() +
                   analysis.get('q_var', {}).get('mean', 0) * self.actor.alpha_var.item() +
                   analysis.get('q_interact', {}).get('mean', 0) * self.actor.alpha_interact.item())

        if abs(total_q) > 1e-6:
            analysis['contribution_ratio'] = {
                'fixed': analysis.get('q_fixed', {}).get('mean', 0) * self.actor.alpha_fixed.item() / total_q,
                'var': analysis.get('q_var', {}).get('mean', 0) * self.actor.alpha_var.item() / total_q,
                'interact': analysis.get('q_interact', {}).get('mean', 0) * self.actor.alpha_interact.item() / total_q
            }

        return analysis
