"""
traffic_env.py
基于车道级Q值分解的5x5多路口交通控制环境

Q值分解：Q(s, a) = Q_fixed(s_fixed, a) + Q_var(s_var, a, c) + Q_interact(s_fixed, c, a)

相位定义：
- 相位0: 东西左转
- 相位2: 南北左转
- 相位4: 东西直行
- 相位6: 南北直行
"""

import logging
import os
import random

import numpy as np
import sumolib
import traci
from gym import spaces

from common_utils import set_random_seeds
from traffic_signal_control import NetworkTopology, Traffic, LocalStateBuffer
from variable_lane_control import (
    CoordinationGraph,
    DYNAMIC_LANES_CONFIG,
    VAR_LANE_DIRECTION,
    build_dynamic_lane_controllers,
)

LIBSUMO = 'LIBSUMO_AS_TRACI' in os.environ

logger = logging.getLogger(__name__)


# ========== 主环境类 ==========
class LaneDecomposedEnv:
    """
    基于车道级Q值分解的5x5多路口交通控制环境
    """

    def __init__(self, seed=42, seq_len=50):
        set_random_seeds(seed)

        self.coord_graph = CoordinationGraph()
        self.seq_len = seq_len

        # 车道特征维度
        self.lane_feature_dim = 4  # 车辆数、等待时间、排队长度、占有率
        self.fixed_lanes_per_direction = 3  # 每个方向3条固定车道
        self.fixed_lane_feature_dim = self.fixed_lanes_per_direction * self.lane_feature_dim  # 12维
        self.var_lane_feature_dim = self.lane_feature_dim + 1  # 4维 + 配置1维 = 5维

        # 路口状态维度
        self.junction_state_dim = 16
        self.local_state_dim = 50

        # 基本参数
        self.delta_time = 10
        self.yellow_time = 3
        self.forbidden_time = 20

        # 时间控制
        self.sim_steps = 0
        self.episode_steps = 0
        self.max_episode_steps = 7200
        self.run = 0

        # 统计变量
        self.vehicle_enter_times = {}
        self.completed_vehicle_travel_times = []
        self.episode_travel_times = []
        self.total_departed_vehicles = 0
        self.total_arrived_vehicles = 0
        self.vehicle_wait_times = {}
        self.episode_wait_times = []
        self.low_level_action_count = 0
        self.total_control_wait_time = 0
        self.total_control_queue_length = 0

        # 新增统计变量
        self.episode_queue_lengths = []
        self.episode_start_time = 0

        # ========== 高层Option追踪变量 ==========
        self._option_start_arrived = 0  # option开始时的到达车辆数
        self._option_start_time = 0  # option开始时间
        self._option_throughput = 0  # 当前option的通过车辆数

        # 配置文件 - 5x5路网
        self.config_file = "dynamic_55.sumocfg"
        self.net = "routes_55.net.xml"

        # 初始化SUMO连接
        if LIBSUMO:
            traci.start([sumolib.checkBinary('sumo'), '-n', self.net])
        else:
            traci.start([sumolib.checkBinary('sumo'), '-n', self.net], label='init_connection')

        # 信号灯智能体（25个）
        self.ts_ids = NetworkTopology.ALL_JUNCTIONS
        self.num_low_agents = len(self.ts_ids)  # 25

        self.agent_id_to_idx = {ts_id: idx for idx, ts_id in enumerate(self.ts_ids)}
        self.agent_idx_to_id = {idx: ts_id for ts_id, idx in self.agent_id_to_idx.items()}
        self.max_neighbors = 4  # 最多4个邻居（上下左右）

        # 车道智能体（12个，来自 variable_lane_control）
        self.lane_agent_ids = self.coord_graph.lane_agents
        self.num_high_agents = len(self.lane_agent_ids)  # 12

        self.lane_agent_id_to_idx = {lane_id: idx for idx, lane_id in enumerate(self.lane_agent_ids)}
        self.lane_agent_idx_to_id = {idx: lane_id for lane_id, idx in self.lane_agent_id_to_idx.items()}
        self.max_lane_neighbors = 2

        # 车道智能体所在路口映射
        self.lane_to_junction = self.coord_graph.lane_to_junction

        # 每个车道智能体的邻居路口
        self.lane_agent_neighbor_junctions = {
            lane_id: NetworkTopology.get_signal_neighbors(self.lane_to_junction[lane_id])
            for lane_id in self.lane_agent_ids
        }

        # 每个车道智能体的局部状态缓冲区
        self.lane_agent_buffers = {
            lane_id: LocalStateBuffer(buffer_size=seq_len, state_dim=self.local_state_dim)
            for lane_id in self.lane_agent_ids
        }

        # ========== 12个可变车道配置（来自 variable_lane_control.py） ==========
        self.dynamic_lanes_config = DYNAMIC_LANES_CONFIG

        # ========== 每个路口的车道映射（来自 traffic_signal_control.py） ==========
        self.junction_lanes_map = NetworkTopology.JUNCTION_LANES_MAP

        # 可变车道所在路口的可变车道方向（来自 variable_lane_control.py）
        self.var_lane_direction = VAR_LANE_DIRECTION

        # 创建控制对象
        self.traffic_lights = {
            ts: Traffic(self, ts, self.delta_time, self.yellow_time)
            for ts in self.ts_ids
        }

        # 可变车道控制对象（Dynamic），统一由 variable_lane_control 构建
        self.traffic_dynamic = build_dynamic_lane_controllers(
            self, forbidden_time=self.forbidden_time, config=self.dynamic_lanes_config
        )

        traci.close()

        # 动作空间定义
        self.high_level_action_space = spaces.Discrete(2)  # 直行/左转
        self.low_level_action_space = spaces.Discrete(4)  # 4个相位

        # 高层观测空间
        self.high_level_observation_space = spaces.Box(
            low=0, high=1,
            shape=(seq_len, self.local_state_dim),
            dtype=np.float32
        )

        # 低层观测空间
        max_low_obs_dim = 48 + 20 + self.max_neighbors * 68 + 12 + 2
        self.low_level_observation_space = spaces.Box(
            low=0, high=50,
            shape=(max_low_obs_dim,),
            dtype=np.float32
        )

        # 高层全局状态维度（用于标准QMIX）
        # 25个路口 * 16维 + 12个可变车道配置 = 412维
        self.high_level_global_state_dim = len(self.ts_ids) * self.junction_state_dim + len(self.lane_agent_ids)

        logger.info(f"5x5车道分解环境初始化完成")
        logger.info(f"信号灯智能体数量: {self.num_low_agents}, 可变车道智能体数量: {self.num_high_agents}")
        logger.info(f"高层全局状态维度: {self.high_level_global_state_dim}")

    @property
    def sim_step(self):
        return traci.simulation.getTime()

    # ========== 高层Option追踪方法 ==========
    def start_option_tracking(self):
        """开始追踪新的option"""
        self._option_start_arrived = self.total_arrived_vehicles
        self._option_start_time = self.sim_step

    def get_option_team_reward(self):
        """
        获取当前option的团队奖励（归一化的通过车辆数）

        归一化方式：通过车辆数 / 时间间隔（秒）
        返回每秒通过的车辆数作为奖励
        """
        current_arrived = self.total_arrived_vehicles
        current_time = self.sim_step

        # 计算option期间的通过车辆数
        throughput = current_arrived - self._option_start_arrived

        # 计算时间间隔
        time_elapsed = current_time - self._option_start_time

        # 归一化：每秒通过车辆数
        if time_elapsed > 0:
            normalized_reward = throughput / time_elapsed
        else:
            normalized_reward = 0.0

        # 记录用于调试
        self._option_throughput = throughput

        return normalized_reward

    def get_option_throughput(self):
        """获取当前option的原始通过车辆数（用于日志）"""
        return self._option_throughput

    # ========== 单条车道特征提取 ==========
    def _get_single_lane_features(self, lane_id):
        """获取单条车道的特征（4维）"""
        try:
            vehicle_count = traci.lane.getLastStepVehicleNumber(lane_id)
            waiting_time = traci.lane.getWaitingTime(lane_id)
            halting_number = traci.lane.getLastStepHaltingNumber(lane_id)
            occupancy = traci.lane.getLastStepOccupancy(lane_id)

            norm_vehicle_count = min(vehicle_count / 20.0, 1.0)
            norm_waiting_time = min(waiting_time / 100.0, 1.0)
            norm_queue_length = min(halting_number * 7.5 / 150.0, 1.0)
            norm_occupancy = min(occupancy / 100.0, 1.0)

            return np.array([norm_vehicle_count, norm_waiting_time, norm_queue_length, norm_occupancy],
                            dtype=np.float32)
        except Exception:
            return np.zeros(4, dtype=np.float32)

    # ========== 固定车道特征提取 ==========
    def _get_fixed_lanes_features(self, junction_id):
        """获取路口所有固定车道的特征（48维）"""
        fixed_features = []
        lane_map = self.junction_lanes_map[junction_id]

        for direction in ['N', 'E', 'S', 'W']:
            base_edge = lane_map[direction]
            # 固定车道索引: 0, 1, 3
            for lane_idx in [0, 1, 3]:
                lane_id = f"{base_edge}_{lane_idx}"
                lane_feat = self._get_single_lane_features(lane_id)
                fixed_features.extend(lane_feat)

        return np.array(fixed_features, dtype=np.float32)

    # ========== 可变车道特征提取 ==========
    def _get_var_lanes_features(self, junction_id, option_actions):
        """获取路口所有可变车道的特征（20维）"""
        var_features = []
        lane_map = self.junction_lanes_map[junction_id]
        var_direction = self.var_lane_direction.get(junction_id, None)

        for direction in ['N', 'E', 'S', 'W']:
            base_edge = lane_map[direction]
            lane_id = f"{base_edge}_2"  # 可变车道索引为2
            lane_feat = self._get_single_lane_features(lane_id)

            # 获取配置
            if var_direction == direction:
                lane_agent_id = f"{junction_id}_{direction}"
                if lane_agent_id in self.lane_agent_id_to_idx:
                    idx = self.lane_agent_id_to_idx[lane_agent_id]
                    config = float(option_actions[idx])
                else:
                    config = 0.5
            else:
                config = 0.5

            var_features.extend(lane_feat)
            var_features.append(config)

        return np.array(var_features, dtype=np.float32)

    # ========== 分解的低层观测 ==========
    def get_decomposed_local_observation(self, agent_id, option_actions):
        """获取单个信号灯智能体的分解式局部观测"""
        # 自身特征
        self_fixed = self._get_fixed_lanes_features(agent_id)
        self_var = self._get_var_lanes_features(agent_id, option_actions)

        # 邻居特征
        neighbors = self.coord_graph.get_signal_neighbors(agent_id)
        neighbor_fixed_list = []
        neighbor_var_list = []
        neighbor_mask = []

        for neighbor_id in neighbors:
            neighbor_fixed = self._get_fixed_lanes_features(neighbor_id)
            neighbor_var = self._get_var_lanes_features(neighbor_id, option_actions)
            neighbor_fixed_list.append(neighbor_fixed)
            neighbor_var_list.append(neighbor_var)
            neighbor_mask.append(1.0)

        # 补齐到max_neighbors
        while len(neighbor_fixed_list) < self.max_neighbors:
            neighbor_fixed_list.append(np.zeros(48, dtype=np.float32))
            neighbor_var_list.append(np.zeros(20, dtype=np.float32))
            neighbor_mask.append(0.0)

        neighbor_fixed_features = np.array(neighbor_fixed_list, dtype=np.float32)
        neighbor_var_features = np.array(neighbor_var_list, dtype=np.float32)
        neighbor_mask = np.array(neighbor_mask, dtype=np.float32)

        # 影响该智能体的可变车道配置
        influencing_lanes = self.coord_graph.get_influencing_lanes(agent_id)
        local_configs = []
        for lane_id in influencing_lanes:
            if lane_id in self.lane_agent_id_to_idx:
                idx = self.lane_agent_id_to_idx[lane_id]
                local_configs.append(float(option_actions[idx]))

        while len(local_configs) < 2:
            local_configs.append(0.0)

        local_config_array = np.array(local_configs[:2], dtype=np.float32)

        return {
            'fixed_features': self_fixed,
            'var_features': self_var,
            'neighbor_fixed_features': neighbor_fixed_features,
            'neighbor_var_features': neighbor_var_features,
            'neighbor_mask': neighbor_mask,
            'option': np.array(option_actions, dtype=np.float32),
            'local_config': local_config_array
        }

    def get_all_decomposed_observations(self, option_actions):
        """获取所有信号灯智能体的分解式局部观测"""
        observations = []
        for agent_id in self.ts_ids:
            obs = self.get_decomposed_local_observation(agent_id, option_actions)
            observations.append(obs)
        return observations

    # ========== 高层相关函数 ==========
    def _get_junction_flow_state(self, junction_id):
        """获取单个路口的流量状态（16维）"""
        flow_features = []
        lane_map = self.junction_lanes_map[junction_id]

        for direction in ['N', 'E', 'S', 'W']:
            base_edge = lane_map[direction]
            for lane_suffix in range(4):
                lane_id = f"{base_edge}_{lane_suffix}"
                try:
                    vehicle_count = traci.lane.getLastStepVehicleNumber(lane_id)
                    normalized_count = min(vehicle_count / 50.0, 1.0)
                except Exception:
                    normalized_count = 0.0
                flow_features.append(normalized_count)

        return np.array(flow_features, dtype=np.float32)

    def _get_local_observation_for_lane_agent(self, lane_agent_id):
        """获取单个车道智能体的局部观测"""
        self_junction = self.lane_to_junction[lane_agent_id]
        self_state = self._get_junction_flow_state(self_junction)

        neighbor_junctions = self.lane_agent_neighbor_junctions[lane_agent_id]
        neighbor_states = []
        for neighbor_junction in neighbor_junctions[:2]:  # 最多取2个邻居
            neighbor_state = self._get_junction_flow_state(neighbor_junction)
            neighbor_states.append(neighbor_state)

        while len(neighbor_states) < 2:
            neighbor_states.append(np.zeros(16, dtype=np.float32))

        neighbor_lane_agents = self.coord_graph.get_lane_neighbors(lane_agent_id)
        neighbor_configs = []
        for neighbor_lane_id in neighbor_lane_agents:
            config = float(self.traffic_dynamic[neighbor_lane_id].current_state)
            neighbor_configs.append(config)

        while len(neighbor_configs) < 2:
            neighbor_configs.append(0.0)

        local_obs = np.concatenate([
            self_state,
            neighbor_states[0],
            neighbor_states[1],
            np.array(neighbor_configs[:2], dtype=np.float32)
        ])

        return local_obs

    def get_high_level_local_observations(self):
        """获取所有车道智能体的局部时序观测"""
        observations = []

        for lane_id in self.lane_agent_ids:
            current_obs = self._get_local_observation_for_lane_agent(lane_id)
            self.lane_agent_buffers[lane_id].add_state(current_obs)
            state_sequence = self.lane_agent_buffers[lane_id].get_sequence()
            observations.append(state_sequence)

        return observations

    def get_high_level_global_state(self):
        """
        获取高层全局状态向量（用于标准QMIX）

        返回：412维向量
        - 25个路口 * 16维 = 400维
        - 12个可变车道配置 = 12维
        """
        global_state = []

        # 所有路口的流量状态
        for junction_id in self.ts_ids:
            junction_state = self._get_junction_flow_state(junction_id)
            global_state.extend(junction_state)

        # 所有可变车道的当前配置
        for lane_id in self.lane_agent_ids:
            config = float(self.traffic_dynamic[lane_id].current_state)
            global_state.append(config)

        return np.array(global_state, dtype=np.float32)

    def get_factored_global_state(self):
        """获取分解的全局状态（保持向后兼容）"""
        global_state = {}

        junction_states = {}
        for junction_id in self.ts_ids:
            junction_states[junction_id] = self._get_junction_flow_state(junction_id)
        global_state['junction_states'] = junction_states

        lane_configs = {}
        for lane_id in self.lane_agent_ids:
            lane_configs[lane_id] = float(self.traffic_dynamic[lane_id].current_state)
        global_state['lane_configs'] = lane_configs

        edge_features = {}
        for lane_id in self.lane_agent_ids:
            neighbors = self.coord_graph.get_lane_neighbors(lane_id)
            for neighbor_id in neighbors:
                edge_key = tuple(sorted([lane_id, neighbor_id]))
                if edge_key not in edge_features:
                    j1 = self.lane_to_junction[lane_id]
                    j2 = self.lane_to_junction[neighbor_id]
                    edge_features[edge_key] = {
                        'config_1': lane_configs[lane_id],
                        'config_2': lane_configs[neighbor_id],
                        'state_1': junction_states[j1],
                        'state_2': junction_states[j2]
                    }
        global_state['edge_features'] = edge_features

        # flat向量（用于标准QMIX）
        global_state['flat'] = self.get_high_level_global_state()

        return global_state

    def high_level_step(self, actions, skip_simulation=False):
        """
        执行高层控制步骤

        返回：
        - next_obs: 下一个局部观测
        - global_state: 全局状态
        - team_reward: 归一化的团队奖励（option期间每秒通过车辆数）
        - done: 是否结束
        - info: 附加信息
        """
        if traci.simulation.getMinExpectedNumber() == 0:
            next_obs = self.get_high_level_local_observations()
            global_state = self.get_factored_global_state()
            return next_obs, global_state, 0.0, True, {}

        # 计算上一个option的团队奖励（如果不是第一次调用）
        team_reward = self.get_option_team_reward()

        # 开始新的option追踪
        self.start_option_tracking()

        need_switches = []
        dynamics_to_switch = []

        for lane_agent_id, action in zip(self.lane_agent_ids, actions):
            dynamic = self.traffic_dynamic[lane_agent_id]
            need_switch = dynamic.set_next_dynamic(action)
            need_switches.append(need_switch)
            if need_switch:
                dynamics_to_switch.append(dynamic)

        if dynamics_to_switch:
            for dynamic in dynamics_to_switch:
                dynamic.set_yellow_dynamic()

            if not skip_simulation:
                for _ in range(self.forbidden_time):
                    traci.simulationStep()
                    self.sim_steps += 1
                    self.update_travel_time_stats()

            for dynamic in dynamics_to_switch:
                dynamic.remove_yellow_dynamic()

        if skip_simulation:
            next_obs = self.get_high_level_local_observations()
            global_state = self.get_factored_global_state()
            return next_obs, global_state, 0.0, False, {'skipped': True}

        next_observations = self.get_high_level_local_observations()
        next_global_state = self.get_factored_global_state()

        info = {
            'team_reward': team_reward,
            'option_throughput': self._option_throughput,
            'switches': need_switches
        }

        return next_observations, next_global_state, team_reward, False, info

    # ========== 低层MARL奖励 ==========
    def _compute_decomposed_reward(self, agent_id, option_actions):
        """计算分解式奖励"""
        traffic = self.traffic_lights[agent_id]

        base_wait = traffic.get_waiting_time()
        base_queue = traffic.get_queue_length()
        total_reward = -(base_wait / 100.0 + base_queue / 100.0)

        neighbor_reward = 0.0
        neighbors = self.coord_graph.get_signal_neighbors(agent_id)
        for neighbor_id in neighbors:
            neighbor_traffic = self.traffic_lights[neighbor_id]
            neighbor_wait = neighbor_traffic.get_waiting_time()
            neighbor_queue = neighbor_traffic.get_queue_length()
            neighbor_reward += -(neighbor_wait / 100.0 + neighbor_queue / 100.0)

        if neighbors:
            neighbor_reward = neighbor_reward * 0.3 / len(neighbors)

        total_reward += neighbor_reward

        return total_reward

    def _compute_low_level_rewards(self, option_actions):
        """计算所有信号灯智能体的奖励"""
        rewards = []
        for agent_id in self.ts_ids:
            reward = self._compute_decomposed_reward(agent_id, option_actions)
            rewards.append(reward)
        return rewards

    def get_current_phases_dict(self):
        """获取所有路口当前相位"""
        return {ts_id: traci.trafficlight.getPhase(ts_id) for ts_id in self.ts_ids}

    def identify_skip_yellow_junctions(self, actions, current_phases):
        """标识需要跳过黄灯的路口"""
        skip_yellow = {}
        for ts_id in self.ts_ids:
            current_phase = current_phases[ts_id]
            target_phase = actions[ts_id] * 2
            if current_phase % 2 != 0:
                current_phase -= 1
            skip_yellow[ts_id] = (current_phase != target_phase)
        return skip_yellow

    def low_level_step(self, actions, low_actions_dict, option_actions):
        """执行低层控制步骤"""
        if traci.simulation.getMinExpectedNumber() == 0:
            next_obs = self.get_all_decomposed_observations(option_actions)
            rewards = [0.0] * self.num_low_agents
            return next_obs, rewards, True, {}

        self.collect_low_level_action_stats()

        current_phases = self.get_current_phases_dict()
        switch_yellow = self.identify_skip_yellow_junctions(low_actions_dict, current_phases)

        for ts_id, action in zip(self.ts_ids, actions):
            traffic = self.traffic_lights[ts_id]
            traffic.set_phase(action, switch_yellow[ts_id])

        for _ in range(self.yellow_time):
            traci.simulationStep()
            self.sim_steps += 1
            self.update_travel_time_stats()

        for ts_id, action in zip(self.ts_ids, actions):
            self.traffic_lights[ts_id].set_next_phase(action)

        for _ in range(self.delta_time):
            if traci.simulation.getMinExpectedNumber() == 0:
                break
            traci.simulationStep()
            self.sim_steps += 1
            self.update_travel_time_stats()

        self.episode_steps += 1
        rewards = self._compute_low_level_rewards(option_actions)
        done = (traci.simulation.getMinExpectedNumber() == 0)
        next_observations = self.get_all_decomposed_observations(option_actions)

        info = {
            'individual_rewards': rewards
        }

        return next_observations, rewards, done, info

    # ========== 兼容旧接口 ==========
    def get_local_observation(self, agent_id, option_actions):
        """兼容旧接口"""
        return self.get_decomposed_local_observation(agent_id, option_actions)

    def get_all_local_observations(self, option_actions):
        """兼容旧接口"""
        return self.get_all_decomposed_observations(option_actions)

    # ========== 辅助函数 ==========
    def get_traffic_stats(self):
        """获取交通统计信息"""
        total_wait = 0
        total_queue = 0
        total_occupancy = 0
        valid_lanes = 0

        for ts_id in self.ts_ids:
            traffic = self.traffic_lights[ts_id]
            for lane_id in traffic.lanes:
                valid_lanes += 1
                try:
                    total_wait += traci.lane.getWaitingTime(lane_id)
                    total_queue += traci.lane.getLastStepHaltingNumber(lane_id) * 7.5
                    total_occupancy += traci.lane.getLastStepOccupancy(lane_id)
                except Exception:
                    pass

        return {
            'mean_wait_time': total_wait / max(valid_lanes, 1),
            'mean_queue_length': total_queue / max(valid_lanes, 1),
            'mean_occupancy': total_occupancy / max(valid_lanes, 1),
            'total_wait_time': total_wait,
            'total_queue_length': total_queue,
        }

    def collect_low_level_action_stats(self):
        """收集低层动作统计"""
        self.low_level_action_count += 1
        current_stats = self.get_traffic_stats()
        self.total_control_wait_time += current_stats['total_wait_time']
        self.total_control_queue_length += current_stats['total_queue_length']

    def update_travel_time_stats(self):
        """更新车辆通行时间和等待时间统计"""
        current_time = traci.simulation.getTime()

        for veh_id in traci.simulation.getDepartedIDList():
            self.vehicle_enter_times[veh_id] = current_time
            self.vehicle_wait_times[veh_id] = 0.0
            self.total_departed_vehicles += 1

        for veh_id in traci.vehicle.getIDList():
            if veh_id in self.vehicle_wait_times:
                self.vehicle_wait_times[veh_id] = traci.vehicle.getAccumulatedWaitingTime(veh_id)

        for veh_id in traci.simulation.getArrivedIDList():
            if veh_id in self.vehicle_enter_times:
                travel_time = current_time - self.vehicle_enter_times[veh_id]
                self.completed_vehicle_travel_times.append(travel_time)
                self.episode_travel_times.append(travel_time)

                if veh_id in self.vehicle_wait_times:
                    self.episode_wait_times.append(self.vehicle_wait_times[veh_id])
                    del self.vehicle_wait_times[veh_id]

                self.total_arrived_vehicles += 1
                del self.vehicle_enter_times[veh_id]

        # 记录当前排队长度
        total_queue = 0
        for ts_id in self.ts_ids:
            total_queue += self.traffic_lights[ts_id].get_queue_length()
        avg_queue = total_queue / len(self.ts_ids)
        self.episode_queue_lengths.append(avg_queue)

    def get_episode_travel_time_stats(self):
        """获取平均行程时间"""
        return np.mean(self.episode_travel_times) if self.episode_travel_times else 0.0

    def get_episode_wait_time_stats(self):
        """获取平均等待时间"""
        return np.mean(self.episode_wait_times) if self.episode_wait_times else 0.0

    def get_episode_throughput_stats(self):
        """获取吞吐量"""
        return self.total_arrived_vehicles

    def get_episode_queue_length_stats(self):
        """获取回合平均排队长度"""
        if self.episode_queue_lengths:
            return np.mean(self.episode_queue_lengths)
        return 0.0

    def get_throughput_per_minute(self):
        """获取每分钟吞吐量"""
        current_time = self.sim_step
        elapsed_minutes = (current_time - self.episode_start_time) / 60.0

        if elapsed_minutes > 0:
            return self.total_arrived_vehicles / elapsed_minutes
        return 0.0

    def get_dynamic_lane_changes(self):
        """获取动态车道改变次数"""
        return {lane_id: self.traffic_dynamic[lane_id].get_change_count()
                for lane_id in self.lane_agent_ids}

    def print_episode_statistics(self):
        """打印回合统计信息"""
        print(f"\n=== 回合 {self.run} 统计 (5x5车道分解版本) ===")
        print(f"仿真时间: {self.sim_step:.0f}秒")
        print(f"Travel Time: {self.get_episode_travel_time_stats():.2f}秒")
        print(f"Wait Time: {self.get_episode_wait_time_stats():.2f}秒")
        print(f"Throughput: {self.total_arrived_vehicles}辆")
        print(f"Avg Queue Length: {self.get_episode_queue_length_stats():.2f}辆")
        print(f"Throughput/min: {self.get_throughput_per_minute():.2f}辆/分钟")
        print(f"动态车道改变次数: {sum(self.get_dynamic_lane_changes().values())}次")
        print("=" * 50)

    def reset(self):
        """重置环境"""
        if self.run != 0:
            traci.close()
        self.run += 1

        # 重置统计
        self.sim_steps = 0
        self.episode_steps = 0
        self.vehicle_enter_times = {}
        self.completed_vehicle_travel_times = []
        self.episode_travel_times = []
        self.vehicle_wait_times = {}
        self.episode_wait_times = []
        self.total_departed_vehicles = 0
        self.total_arrived_vehicles = 0
        self.low_level_action_count = 0
        self.total_control_wait_time = 0
        self.total_control_queue_length = 0
        self.episode_queue_lengths = []
        self.episode_start_time = 0

        # 重置option追踪
        self._option_start_arrived = 0
        self._option_start_time = 0
        self._option_throughput = 0

        # 重置状态缓冲区
        for lane_id in self.lane_agent_ids:
            self.lane_agent_buffers[lane_id].reset()

        # 重启SUMO
        sumo_binary = sumolib.checkBinary('sumo')
        sumo_cmd = [sumo_binary, "-c", self.config_file,
                    '--start', '--quit-on-end', '--step-length', '1', '--no-warnings']
        traci.start(sumo_cmd)

        self.episode_start_time = traci.simulation.getTime()

        # 重新初始化控制对象
        self.traffic_lights = {
            ts: Traffic(self, ts, self.delta_time, self.yellow_time)
            for ts in self.ts_ids
        }
        self.traffic_dynamic = build_dynamic_lane_controllers(
            self, forbidden_time=self.forbidden_time, config=self.dynamic_lanes_config
        )

        # 随机初始配置
        initial_high_actions = [random.randint(0, 1) for _ in range(self.num_high_agents)]
        for lane_agent_id, action in zip(self.lane_agent_ids, initial_high_actions):
            self.traffic_dynamic[lane_agent_id].set_next_dynamic(action)
            self.traffic_dynamic[lane_agent_id].remove_yellow_dynamic()

        # 确保初始相位为绿灯
        for ts_id in self.ts_ids:
            current_phase = traci.trafficlight.getPhase(ts_id)
            if current_phase % 2 != 0:
                traci.trafficlight.setPhase(ts_id, current_phase - 1)

        # 初始化状态缓冲区
        for lane_id in self.lane_agent_ids:
            initial_obs = self._get_local_observation_for_lane_agent(lane_id)
            self.lane_agent_buffers[lane_id].add_state(initial_obs)

        # 初始化option追踪
        self.start_option_tracking()

        # 获取初始观测
        high_observations = self.get_high_level_local_observations()
        global_state = self.get_factored_global_state()
        low_observations = self.get_all_decomposed_observations(initial_high_actions)

        return high_observations, global_state, low_observations

    def close(self):
        """关闭环境"""
        traci.close()


# 兼容性别名
FactoredQMIXEnv = LaneDecomposedEnv
