"""
traffic_signal_control.py
路网拓扑 + 固定信号灯（25个路口）控制模块

"""

from collections import deque

import numpy as np
import traci


# ========== 5x5路网拓扑定义 ==========
class NetworkTopology:
    """5x5路网拓扑结构"""

    # 路口布局（从下到上，从左到右）
    JUNCTION_GRID = [
        ["J1", "J2", "J3", "J4", "J5"],  # 第1行(底)
        ["J8", "J9", "J10", "J11", "J12"],  # 第2行
        ["J15", "J16", "J17", "J18", "J19"],  # 第3行
        ["J22", "J23", "J24", "J25", "J26"],  # 第4行
        ["J29", "J30", "J31", "J32", "J33"],  # 第5行(顶)
    ]

    # 所有信号灯路口ID
    ALL_JUNCTIONS = [
        "J1", "J2", "J3", "J4", "J5",
        "J8", "J9", "J10", "J11", "J12",
        "J15", "J16", "J17", "J18", "J19",
        "J22", "J23", "J24", "J25", "J26",
        "J29", "J30", "J31", "J32", "J33"
    ]

    # 路口位置映射 (row, col)，row从0开始（底部），col从0开始（左边）
    JUNCTION_POSITIONS = {
        "J1": (0, 0), "J2": (0, 1), "J3": (0, 2), "J4": (0, 3), "J5": (0, 4),
        "J8": (1, 0), "J9": (1, 1), "J10": (1, 2), "J11": (1, 3), "J12": (1, 4),
        "J15": (2, 0), "J16": (2, 1), "J17": (2, 2), "J18": (2, 3), "J19": (2, 4),
        "J22": (3, 0), "J23": (3, 1), "J24": (3, 2), "J25": (3, 3), "J26": (3, 4),
        "J29": (4, 0), "J30": (4, 1), "J31": (4, 2), "J32": (4, 3), "J33": (4, 4),
    }

    # 每个路口的车道映射
    # 格式: {路口ID: {方向: 边ID}}，方向顺序: N(北), E(东), S(南), W(西)
    JUNCTION_LANES_MAP = {
        # 第1行
        "J1": {"N": "E53", "E": "E1", "S": "-E37", "W": "-E7"},
        "J2": {"N": "E55", "E": "-E2", "S": "-E65", "W": "-E1"},
        "J3": {"N": "E57", "E": "-E3", "S": "-E39", "W": "E2"},
        "J4": {"N": "E59", "E": "-E5", "S": "-E40", "W": "E3"},
        "J5": {"N": "E61", "E": "-E6", "S": "-E41", "W": "E5"},

        # 第2行
        "J8": {"N": "E52", "E": "-E9", "S": "-E53", "W": "E8"},
        "J9": {"N": "E54", "E": "-E10", "S": "-E55", "W": "E9"},
        "J10": {"N": "E56", "E": "-E11", "S": "-E57", "W": "E10"},
        "J11": {"N": "E58", "E": "-E12", "S": "-E59", "W": "E11"},
        "J12": {"N": "E60", "E": "-E13", "S": "-E61", "W": "E12"},

        # 第3行
        "J15": {"N": "E43", "E": "-E15", "S": "-E52", "W": "E14"},
        "J16": {"N": "-E45", "E": "-E16", "S": "-E54", "W": "E15"},
        "J17": {"N": "E47", "E": "-E17", "S": "-E56", "W": "E16"},
        "J18": {"N": "E49", "E": "-E18", "S": "-E58", "W": "E17"},
        "J19": {"N": "E51", "E": "-E19", "S": "-E60", "W": "E18"},

        # 第4行
        "J22": {"N": "E42", "E": "-E21", "S": "-E43", "W": "E64"},
        "J23": {"N": "E44", "E": "-E22", "S": "E45", "W": "E21"},
        "J24": {"N": "E46", "E": "-E23", "S": "-E47", "W": "E22"},
        "J25": {"N": "E48", "E": "-E24", "S": "-E49", "W": "E23"},
        "J26": {"N": "E63", "E": "-E25", "S": "-E51", "W": "E24"},

        # 第5行
        "J29": {"N": "E32", "E": "-E27", "S": "-E42", "W": "E26"},
        "J30": {"N": "E33", "E": "-E28", "S": "-E44", "W": "E27"},
        "J31": {"N": "E34", "E": "-E29", "S": "-E46", "W": "E28"},
        "J32": {"N": "E35", "E": "-E30", "S": "-E48", "W": "E29"},
        "J33": {"N": "E62", "E": "-E31", "S": "-E63", "W": "E30"},
    }

    @classmethod
    def get_signal_neighbors(cls, junction_id):
        """获取信号灯智能体的邻居（上下左右相邻的路口）"""
        if junction_id not in cls.JUNCTION_POSITIONS:
            return []

        row, col = cls.JUNCTION_POSITIONS[junction_id]
        neighbors = []

        # 上下左右四个方向
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 下、上、左、右

        for dr, dc in directions:
            new_row, new_col = row + dr, col + dc
            if 0 <= new_row < 5 and 0 <= new_col < 5:
                neighbor_id = cls.JUNCTION_GRID[new_row][new_col]
                neighbors.append(neighbor_id)

        return neighbors


# ========== 局部状态缓冲区 ==========
class LocalStateBuffer:
    """局部状态历史缓冲区（供高层LSTM时序输入使用）"""

    def __init__(self, buffer_size=50, state_dim=48):
        self.buffer_size = buffer_size
        self.state_dim = state_dim
        self.buffer = deque(maxlen=buffer_size)
        self.initialized = False

    def add_state(self, state):
        if isinstance(state, np.ndarray):
            state = state.copy()
        else:
            state = np.array(state, dtype=np.float32)

        if len(state) != self.state_dim:
            if len(state) < self.state_dim:
                state = np.pad(state, (0, self.state_dim - len(state)), 'constant')
            else:
                state = state[:self.state_dim]

        self.buffer.append(state)
        if not self.initialized:
            self.initialized = True

    def get_sequence(self):
        if not self.initialized:
            return np.zeros((self.buffer_size, self.state_dim), dtype=np.float32)

        states = list(self.buffer)
        if len(states) < self.buffer_size:
            first_state = states[0] if states else np.zeros(self.state_dim, dtype=np.float32)
            padding_needed = self.buffer_size - len(states)
            padded_states = [first_state] * padding_needed + states
            return np.array(padded_states, dtype=np.float32)
        else:
            return np.array(states, dtype=np.float32)

    def reset(self):
        self.buffer.clear()
        self.initialized = False

    def __len__(self):
        return len(self.buffer)


# ========== 固定信号灯控制类 ==========
class Traffic:
    """红绿灯控制类（固定信号灯相位切换，25个路口通用）"""

    def __init__(self, env, tl_id, delta_time, yellow_time):
        self.env = env
        self.id = tl_id
        self.delta_time = delta_time
        self.yellow_time = yellow_time
        self.next_action_time = 0

        self.lanes = list(dict.fromkeys(traci.trafficlight.getControlledLanes(self.id)))
        self.current_phase = traci.trafficlight.getPhase(self.id)

        if self.current_phase % 2 != 0:
            self.current_phase = self.current_phase - 1
            traci.trafficlight.setPhase(self.id, self.current_phase)

        self.last_phase = self.current_phase

    @property
    def time_to_act(self):
        return self.env.sim_step >= self.next_action_time

    def set_phase(self, action, switch_yellow):
        new_phase_number = action * 2
        current_phase = self.current_phase

        if switch_yellow:
            if current_phase % 2 == 0:
                yellow_phase = current_phase + 1
                traci.trafficlight.setPhase(self.id, yellow_phase)
            self.next_action_time = self.env.sim_step + self.yellow_time
        else:
            if current_phase % 2 != 0:
                green_phase = current_phase - 1
                traci.trafficlight.setPhase(self.id, green_phase)
                current_phase = green_phase
            self.next_action_time = self.env.sim_step + self.yellow_time

    def set_next_phase(self, action):
        new_phase_number = action * 2
        traci.trafficlight.setPhase(self.id, new_phase_number)
        self.last_phase = self.current_phase
        self.current_phase = new_phase_number
        self.next_action_time = self.env.sim_step + self.delta_time

    def get_queue_length(self):
        return sum(traci.lane.getLastStepHaltingNumber(lane_id)
                   for lane_id in self.lanes)

    def get_waiting_time(self):
        return sum(traci.lane.getWaitingTime(lane_id)
                   for lane_id in self.lanes)
