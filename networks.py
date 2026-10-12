"""
networks.py
神经网络定义模块

包含：
1. 高层（12个可变车道智能体，标准QMIX）
   - LocalTemporalActorNetwork: 局部时序 Actor 网络
   - QMixerNetwork: 标准 QMIX Mixing Network
2. 低层（25个信号灯智能体，车道级Q值分解）
   - QFixedNetwork: 固定车道Q值网络
   - QVarNetwork: 可变车道Q值网络
   - QInteractNetwork: 交互效应Q值网络
   - LaneDecomposedActorNetwork: 组合上述三者的 Actor 网络
     Q(s, a) = Q_fixed(s_fixed, a) + Q_var(s_var, a, c) + Q_interact(s_fixed, c, a)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 高层网络（12个可变车道智能体）- QMIX
# ============================================================================

class LocalTemporalActorNetwork(nn.Module):
    """局部时序车道智能体Actor网络"""

    def __init__(self, local_state_dim=50, seq_len=50, hidden_dim=128):
        super(LocalTemporalActorNetwork, self).__init__()
        self.local_state_dim = local_state_dim
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim

        self.self_encoder = nn.Sequential(
            nn.Linear(16, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        self.neighbor_encoder = nn.Sequential(
            nn.Linear(32, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        self.config_encoder = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU()
        )

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim // 2 + hidden_dim // 2 + 16, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )

        self.temporal_attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 2)
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=0.5)
            nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, nn.LSTM):
            for name, param in m.named_parameters():
                if 'weight_ih' in name:
                    nn.init.orthogonal_(param.data)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(param.data)
                elif 'bias' in name:
                    param.data.fill_(0)

    def forward(self, state_sequence):
        if state_sequence.dim() == 2:
            state_sequence = state_sequence.unsqueeze(0)

        batch_size, seq_len, state_dim = state_sequence.shape

        self_state = state_sequence[:, :, :16]
        neighbor_state = state_sequence[:, :, 16:48]
        config_state = state_sequence[:, :, 48:50]

        self_feat = self.self_encoder(self_state)
        neighbor_feat = self.neighbor_encoder(neighbor_state)
        config_feat = self.config_encoder(config_state)

        combined = torch.cat([self_feat, neighbor_feat, config_feat], dim=-1)
        fused = self.fusion(combined)

        lstm_out, (hidden, cell) = self.lstm(fused)

        attention_scores = self.temporal_attention(lstm_out)
        attention_weights = F.softmax(attention_scores, dim=1)

        context = torch.sum(lstm_out * attention_weights, dim=1)

        value = self.value_stream(context)
        advantage = self.advantage_stream(context)
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)

        return q_values


class QMixerNetwork(nn.Module):
    """标准QMIX Mixing Network"""

    def __init__(self, num_agents=12, state_dim=412, embed_dim=64):
        super(QMixerNetwork, self).__init__()
        self.num_agents = num_agents
        self.state_dim = state_dim
        self.embed_dim = embed_dim

        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, num_agents * embed_dim)
        )

        self.hyper_b1 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )

        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )

        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1)
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight, gain=0.5)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    def forward(self, agent_q_values, global_state):
        batch_size = agent_q_values.size(0)

        w1 = torch.abs(self.hyper_w1(global_state))
        w1 = w1.view(batch_size, self.num_agents, self.embed_dim)

        b1 = self.hyper_b1(global_state).view(batch_size, 1, self.embed_dim)

        agent_q = agent_q_values.unsqueeze(1)
        hidden = torch.bmm(agent_q, w1) + b1
        hidden = F.elu(hidden)

        w2 = torch.abs(self.hyper_w2(global_state))
        w2 = w2.view(batch_size, self.embed_dim, 1)

        b2 = self.hyper_b2(global_state).view(batch_size, 1, 1)

        q_tot = torch.bmm(hidden, w2) + b2
        q_tot = q_tot.squeeze(-1)

        return q_tot


# ============================================================================
# 低层网络（25个信号灯智能体）- 车道级Q值分解
# ============================================================================

class QFixedNetwork(nn.Module):
    """固定车道Q值网络"""

    def __init__(self, fixed_dim=48, max_neighbors=4, hidden_dim=128):
        super(QFixedNetwork, self).__init__()
        self.fixed_dim = fixed_dim
        self.max_neighbors = max_neighbors
        self.hidden_dim = hidden_dim

        self.self_encoder = nn.Sequential(
            nn.Linear(fixed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        self.neighbor_encoder = nn.Sequential(
            nn.Linear(fixed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 4)
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight, gain=0.5)
            nn.init.constant_(m.bias, 0.0)

    def forward(self, self_fixed, neighbor_fixed, neighbor_mask):
        batch_size = self_fixed.size(0)

        self_feat = self.self_encoder(self_fixed)

        neighbor_fixed_flat = neighbor_fixed.view(-1, self.fixed_dim)
        neighbor_feat_flat = self.neighbor_encoder(neighbor_fixed_flat)
        neighbor_feat = neighbor_feat_flat.view(batch_size, self.max_neighbors, self.hidden_dim)

        self_expanded = self_feat.unsqueeze(1).expand(-1, self.max_neighbors, -1)
        attention_input = torch.cat([self_expanded, neighbor_feat], dim=-1)
        attention_scores = self.attention(attention_input).squeeze(-1)

        attention_scores = attention_scores.masked_fill(neighbor_mask == 0, -1e4)
        attention_weights = F.softmax(attention_scores, dim=-1)

        aggregated_neighbor = torch.sum(neighbor_feat * attention_weights.unsqueeze(-1), dim=1)

        combined = torch.cat([self_feat, aggregated_neighbor], dim=-1)
        fused = self.fusion(combined)

        value = self.value_stream(fused)
        advantage = self.advantage_stream(fused)
        q_fixed = value + advantage - advantage.mean(dim=1, keepdim=True)

        return q_fixed


class QVarNetwork(nn.Module):
    """可变车道Q值网络"""

    def __init__(self, var_dim=20, max_neighbors=4, hidden_dim=64):
        super(QVarNetwork, self).__init__()
        self.var_dim = var_dim
        self.max_neighbors = max_neighbors
        self.hidden_dim = hidden_dim

        self.self_encoder = nn.Sequential(
            nn.Linear(var_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        self.neighbor_encoder = nn.Sequential(
            nn.Linear(var_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 4)
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight, gain=0.5)
            nn.init.constant_(m.bias, 0.0)

    def forward(self, self_var, neighbor_var, neighbor_mask):
        batch_size = self_var.size(0)

        self_feat = self.self_encoder(self_var)

        neighbor_var_flat = neighbor_var.view(-1, self.var_dim)
        neighbor_feat_flat = self.neighbor_encoder(neighbor_var_flat)
        neighbor_feat = neighbor_feat_flat.view(batch_size, self.max_neighbors, self.hidden_dim)

        mask_expanded = neighbor_mask.unsqueeze(-1).expand(-1, -1, self.hidden_dim)
        masked_neighbor = neighbor_feat * mask_expanded
        neighbor_sum = masked_neighbor.sum(dim=1)
        neighbor_count = neighbor_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        aggregated_neighbor = neighbor_sum / neighbor_count

        combined = torch.cat([self_feat, aggregated_neighbor], dim=-1)
        fused = self.fusion(combined)

        q_var = self.output(fused)

        return q_var


class QInteractNetwork(nn.Module):
    """交互效应Q值网络"""

    def __init__(self, fixed_dim=48, config_dim=2, hidden_dim=64):
        super(QInteractNetwork, self).__init__()
        self.fixed_dim = fixed_dim
        self.config_dim = config_dim
        self.hidden_dim = hidden_dim

        self.fixed_encoder = nn.Sequential(
            nn.Linear(fixed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        self.config_encoder = nn.Sequential(
            nn.Linear(config_dim, 16),
            nn.ReLU()
        )

        self.interaction = nn.Sequential(
            nn.Linear(hidden_dim + 16, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        self.phase_interact = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1)
            ) for _ in range(4)
        ])

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight, gain=0.3)
            nn.init.constant_(m.bias, 0.0)

    def forward(self, self_fixed, local_config):
        fixed_feat = self.fixed_encoder(self_fixed)
        config_feat = self.config_encoder(local_config)

        combined = torch.cat([fixed_feat, config_feat], dim=-1)
        interact_feat = self.interaction(combined)

        phase_effects = []
        for phase_net in self.phase_interact:
            effect = phase_net(interact_feat)
            phase_effects.append(effect)

        q_interact = torch.cat(phase_effects, dim=-1)

        return q_interact


class LaneDecomposedActorNetwork(nn.Module):
    """车道级Q值分解的Actor网络：Q = alpha_fixed*Q_fixed + alpha_var*Q_var + alpha_interact*Q_interact"""

    def __init__(self, fixed_dim=48, var_dim=20, config_dim=2, max_neighbors=4,
                 fixed_hidden=128, var_hidden=64, interact_hidden=64):
        super(LaneDecomposedActorNetwork, self).__init__()

        self.q_fixed = QFixedNetwork(
            fixed_dim=fixed_dim,
            max_neighbors=max_neighbors,
            hidden_dim=fixed_hidden
        )

        self.q_var = QVarNetwork(
            var_dim=var_dim,
            max_neighbors=max_neighbors,
            hidden_dim=var_hidden
        )

        self.q_interact = QInteractNetwork(
            fixed_dim=fixed_dim,
            config_dim=config_dim,
            hidden_dim=interact_hidden
        )

        self.alpha_fixed = nn.Parameter(torch.tensor(1.0))
        self.alpha_var = nn.Parameter(torch.tensor(0.5))
        self.alpha_interact = nn.Parameter(torch.tensor(0.3))

    def forward(self, self_fixed, self_var, neighbor_fixed, neighbor_var,
                neighbor_mask, local_config):
        q_fixed = self.q_fixed(self_fixed, neighbor_fixed, neighbor_mask)
        q_var = self.q_var(self_var, neighbor_var, neighbor_mask)
        q_interact = self.q_interact(self_fixed, local_config)

        q_total = (self.alpha_fixed * q_fixed +
                   self.alpha_var * q_var +
                   self.alpha_interact * q_interact)

        q_components = {
            'q_fixed': q_fixed,
            'q_var': q_var,
            'q_interact': q_interact,
            'alpha_fixed': self.alpha_fixed.item(),
            'alpha_var': self.alpha_var.item(),
            'alpha_interact': self.alpha_interact.item()
        }

        return q_total, q_components


@torch.no_grad()
def nonpositive_coupling(actor, self_fixed, self_var, neighbor_fixed, neighbor_var,
                         neighbor_mask, local_config, valid=None):
    was_training = actor.training
    actor.eval()

    if valid is None:
        valid = torch.ones_like(local_config)

    q_fixed = actor.alpha_fixed * actor.q_fixed(self_fixed, neighbor_fixed, neighbor_mask)
    q_var = actor.alpha_var * actor.q_var(self_var, neighbor_var, neighbor_mask)
    q_coupling = actor.alpha_interact * actor.q_interact(self_fixed, local_config)

    k = local_config.shape[-1]
    best = q_coupling.clone()
    for m in range(2 ** k):
        bits = torch.tensor([float((m >> j) & 1) for j in range(k)],
                            dtype=local_config.dtype, device=local_config.device)
        c = bits.expand_as(local_config) * valid + local_config * (1 - valid)
        best = torch.maximum(best, actor.alpha_interact * actor.q_interact(self_fixed, c))

    actor.train(was_training)

    q_fixed_bar = q_fixed + best
    q_coupling_bar = q_coupling - best

    return q_fixed_bar, q_var, q_coupling_bar
