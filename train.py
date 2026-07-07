"""
train.py
5x5路网车道级Q值分解训练/评估入口脚本

用法：
    python train.py
"""

import logging
import os
import time
import traceback

import numpy as np
import torch

from common_utils import set_random_seeds, setup_logging
from high_level_controller import StandardQMIXHighLevelController
from low_level_controller import LaneDecomposedLowLevelController
from traffic_env import LaneDecomposedEnv

logger = logging.getLogger(__name__)


# ============================================================================
# 训练函数
# ============================================================================

def train_lane_decomposed(env, episodes=200, initial_training=50, eval_interval=10,
                          max_steps=7200, eval_episodes=1, model_dir="models_55_lane_decomposed_optimized",
                          seed=42, use_amp=False):
    """训练5x5车道分解控制器（优化版）"""
    set_random_seeds(seed)

    num_high_agents = 12
    num_low_agents = 25
    local_state_dim = 50
    global_state_dim = env.high_level_global_state_dim
    seq_len = 50

    os.makedirs(model_dir, exist_ok=True)
    logger.info(f"5x5车道分解模型（优化版）将保存到: {model_dir}")

    # 初始化控制器
    high_level = StandardQMIXHighLevelController(
        num_agents=num_high_agents,
        local_state_dim=local_state_dim,
        global_state_dim=global_state_dim,
        seq_len=seq_len,
        seed=seed
    )

    low_level = LaneDecomposedLowLevelController(
        num_agents=num_low_agents,
        seed=seed,
        use_amp=use_amp
    )

    print(f"\n{'=' * 70}")
    print("开始5x5路网车道分解训练（优化版）")
    print(f"{'=' * 70}")
    print(f"路网规模: 5x5 (25个信号灯路口)")
    print(f"高层智能体: {num_high_agents}个可变车道 (标准QMIX)")
    print(f"低层智能体: {num_low_agents}个信号灯 (批量并行处理)")
    print(f"低层Batch size: {low_level.batch_size}")
    print(f"混合精度训练: {use_amp}")
    print(f"探索率衰减: 标准指数衰减 (decay={low_level.epsilon_decay})")
    print(f"{'=' * 70}\n")

    # 记录
    evaluation_results = []
    training_info = {
        'episode_rewards': [],
        'high_rewards': [],
        'low_rewards': [],
        'high_losses': [],
        'low_losses': [],
        'high_epsilons': [],
        'low_epsilons': [],
        'travel_times': [],
        'wait_times': [],
        'throughputs': [],
        'dynamic_lane_changes': [],
        'q_fixed_history': [],
        'q_var_history': [],
        'q_interact_history': [],
        'alpha_fixed_history': [],
        'alpha_var_history': [],
        'alpha_interact_history': [],
        'queue_lengths': [],
        'throughputs_per_minute': [],
        'team_rewards': [],
        'episode_times': [],  # 每回合训练时间
    }

    for episode in range(1, episodes + 1):
        # 环境重置
        high_observations, global_state, low_observations = env.reset()

        # 重置控制器
        high_level.reset()
        low_level.reset()

        episode_reward = 0
        episode_high_reward = 0
        episode_low_reward = 0
        high_losses = []
        low_losses = []
        episode_team_rewards = []

        episode_start_time = time.time()

        # 获取动态更新间隔
        high_update_interval = high_level.get_update_interval()

        print(f"\n回合 {episode}/{episodes}")
        print(f"  高层ε: {high_level.epsilon:.4f}, 低层ε: {low_level.epsilon:.4f}")
        print(f"  低层梯度步数: {low_level.get_gradient_steps()}步/更新")

        step = 0
        current_high_actions = None
        prev_high_observations = None
        prev_global_state_flat = None

        for step in range(max_steps):
            current_time = env.sim_step

            # 高层控制
            high_actions = high_level.select_actions(high_observations, current_time, env)

            prev_high_observations = high_observations
            prev_global_state_flat = global_state['flat'].copy()

            next_high_observations, next_global_state, team_reward, high_done, high_info = \
                env.high_level_step(high_actions)

            episode_high_reward += team_reward
            episode_team_rewards.append(team_reward)

            high_level.store_transition(
                prev_high_observations,
                prev_global_state_flat,
                high_actions,
                team_reward,
                next_high_observations,
                next_global_state['flat'],
                high_done
            )

            if len(high_level.memory) >= high_level.batch_size and step % high_update_interval == 0:
                h_loss = high_level.update()
                if h_loss:
                    high_losses.append(h_loss)

            # 低层控制
            current_high_actions = high_actions
            low_observations = env.get_all_decomposed_observations(current_high_actions)

            low_actions = low_level.select_actions(low_observations)
            low_actions_dict = {ts_id: action for ts_id, action in zip(env.ts_ids, low_actions)}

            next_low_observations, low_rewards, low_done, low_info = env.low_level_step(
                low_actions, low_actions_dict, current_high_actions
            )

            low_level.store_transition(low_observations, low_actions, low_rewards, next_low_observations, low_done)

            avg_low_reward = np.mean(low_rewards)
            episode_low_reward += avg_low_reward
            episode_reward += avg_low_reward

            l_loss = low_level.update()
            if l_loss:
                low_losses.append(l_loss)

            high_observations = next_high_observations
            global_state = next_global_state
            low_observations = next_low_observations

            if low_done:
                break

        # 更新探索率
        high_epsilon = high_level.update_exploration_rate()
        low_epsilon = low_level.update_exploration_rate()

        # 获取统计
        low_stats = low_level.get_statistics()
        high_stats = high_level.get_statistics()

        travel_time = env.get_episode_travel_time_stats()
        throughput = env.get_episode_throughput_stats()
        wait_time = env.get_episode_wait_time_stats()
        dynamic_changes = env.get_dynamic_lane_changes()
        queue_length = env.get_episode_queue_length_stats()
        throughput_per_minute = env.get_throughput_per_minute()

        episode_time = time.time() - episode_start_time
        avg_loss_high = np.mean([h['loss'] for h in high_losses]) if high_losses else 0
        avg_loss_low = np.mean([l['loss'] for l in low_losses]) if low_losses else 0
        avg_team_reward = np.mean(episode_team_rewards) if episode_team_rewards else 0

        print(f"  完成 | 步数={step + 1} | 奖励={episode_reward:.2f} | 耗时={episode_time:.1f}s")
        print(f"  高层团队奖励(平均): {avg_team_reward:.4f} 辆/秒")
        print(f"  Q分解: α_fixed={low_stats.get('alpha_fixed', 0):.3f}, "
              f"α_var={low_stats.get('alpha_var', 0):.3f}, "
              f"α_interact={low_stats.get('alpha_interact', 0):.3f}")
        print(f"  TravelTime={travel_time:.2f}s | WaitTime={wait_time:.2f}s | Throughput={throughput}")

        env.print_episode_statistics()

        # 记录
        training_info['episode_rewards'].append(episode_reward)
        training_info['high_rewards'].append(episode_high_reward)
        training_info['low_rewards'].append(episode_low_reward)
        training_info['high_epsilons'].append(high_epsilon)
        training_info['low_epsilons'].append(low_epsilon)
        training_info['travel_times'].append(travel_time)
        training_info['wait_times'].append(wait_time)
        training_info['throughputs'].append(throughput)
        training_info['dynamic_lane_changes'].append(dynamic_changes)
        training_info['queue_lengths'].append(queue_length)
        training_info['throughputs_per_minute'].append(throughput_per_minute)
        training_info['team_rewards'].append(avg_team_reward)
        training_info['episode_times'].append(episode_time)

        training_info['alpha_fixed_history'].append(low_stats.get('alpha_fixed', 0))
        training_info['alpha_var_history'].append(low_stats.get('alpha_var', 0))
        training_info['alpha_interact_history'].append(low_stats.get('alpha_interact', 0))

        if 'avg_q_fixed' in low_stats:
            training_info['q_fixed_history'].append(low_stats['avg_q_fixed'])
        if 'avg_q_var' in low_stats:
            training_info['q_var_history'].append(low_stats['avg_q_var'])
        if 'avg_q_interact' in low_stats:
            training_info['q_interact_history'].append(low_stats['avg_q_interact'])

        if high_losses:
            training_info['high_losses'].append(avg_loss_high)
        if low_losses:
            training_info['low_losses'].append(avg_loss_low)

        # 评估
        if episode == initial_training or (
                episode > initial_training and (episode - initial_training) % eval_interval == 0):
            print(f"\n{'=' * 40}")
            print(f"第 {episode} 回合评估")
            print(f"{'=' * 40}")

            eval_results = evaluate_lane_decomposed(env, high_level, low_level,
                                                    num_episodes=eval_episodes, max_steps=max_steps)
            eval_results['episode'] = episode
            evaluation_results.append(eval_results)

            decomp_analysis = low_level.get_q_decomposition_analysis()
            if decomp_analysis:
                print(f"\nQ值分解分析:")
                for key in ['q_fixed', 'q_var', 'q_interact']:
                    if key in decomp_analysis:
                        print(f"  {key}: mean={decomp_analysis[key]['mean']:.4f}, "
                              f"std={decomp_analysis[key]['std']:.4f}")
                if 'contribution_ratio' in decomp_analysis:
                    print(f"  贡献比例: fixed={decomp_analysis['contribution_ratio']['fixed']:.2%}, "
                          f"var={decomp_analysis['contribution_ratio']['var']:.2%}, "
                          f"interact={decomp_analysis['contribution_ratio']['interact']:.2%}")

            print(f"\n评估结果: 平均奖励={eval_results['avg_reward']:.2f}, "
                  f"TravelTime={eval_results['avg_travel_time']:.2f}s")
            print(f"{'=' * 40}\n")

        # 定期保存
        if episode % 50 == 0:
            save_path = os.path.join(model_dir, f'checkpoint_ep{episode}.pt')
            torch.save({
                'episode': episode,
                'high_level_actor': high_level.actor.state_dict(),
                'high_level_mixer': high_level.mixer.state_dict(),
                'low_level_actor': low_level.actor.state_dict(),
            }, save_path)
            logger.info(f"保存检查点到: {save_path}")

    # 保存最终模型
    final_save_path = os.path.join(model_dir, 'final_model.pt')
    torch.save({
        'high_level_actor': high_level.actor.state_dict(),
        'high_level_mixer': high_level.mixer.state_dict(),
        'low_level_actor': low_level.actor.state_dict(),
    }, final_save_path)
    logger.info(f"保存最终模型到: {final_save_path}")

    # 打印训练时间统计
    avg_episode_time = np.mean(training_info['episode_times'])
    total_training_time = sum(training_info['episode_times'])
    print(f"\n训练时间统计:")
    print(f"  平均每回合时间: {avg_episode_time:.1f}s")
    print(f"  总训练时间: {total_training_time / 60:.1f}分钟")

    return evaluation_results, training_info


def evaluate_lane_decomposed(env, high_level, low_level, num_episodes=1, max_steps=7200):
    """评估5x5车道分解控制器"""
    original_high_epsilon = high_level.epsilon
    original_low_epsilon = low_level.epsilon

    high_level.epsilon = 0.0
    low_level.epsilon = 0.0

    episode_rewards = []
    episode_travel_times = []
    episode_wait_times = []
    episode_throughputs = []
    episode_queue_lengths = []
    episode_throughputs_per_minute = []

    for episode in range(1, num_episodes + 1):
        high_observations, global_state, low_observations = env.reset()

        high_level.reset()
        low_level.reset()

        episode_reward = 0

        for step in range(max_steps):
            current_time = env.sim_step

            high_actions = high_level.select_actions(high_observations, current_time, env)
            next_high_observations, next_global_state, team_reward, high_done, _ = \
                env.high_level_step(high_actions)

            current_high_actions = high_actions
            low_observations = env.get_all_decomposed_observations(current_high_actions)
            low_actions = low_level.select_actions(low_observations)
            low_actions_dict = {ts_id: action for ts_id, action in zip(env.ts_ids, low_actions)}

            next_low_observations, low_rewards, low_done, _ = env.low_level_step(
                low_actions, low_actions_dict, current_high_actions
            )

            episode_reward += np.mean(low_rewards)

            high_observations = next_high_observations
            global_state = next_global_state
            low_observations = next_low_observations

            if low_done:
                break

        episode_rewards.append(episode_reward)
        episode_travel_times.append(env.get_episode_travel_time_stats())
        episode_wait_times.append(env.get_episode_wait_time_stats())
        episode_throughputs.append(env.get_episode_throughput_stats())
        episode_queue_lengths.append(env.get_episode_queue_length_stats())
        episode_throughputs_per_minute.append(env.get_throughput_per_minute())

        env.print_episode_statistics()

    high_level.epsilon = original_high_epsilon
    low_level.epsilon = original_low_epsilon

    return {
        'avg_reward': np.mean(episode_rewards),
        'avg_travel_time': np.mean(episode_travel_times),
        'avg_wait_time': np.mean(episode_wait_times),
        'avg_throughput': np.mean(episode_throughputs),
        'avg_queue_length': np.mean(episode_queue_lengths),
        'avg_throughput_per_minute': np.mean(episode_throughputs_per_minute),
        'episode_rewards': episode_rewards,
        'episode_travel_times': episode_travel_times,
        'episode_queue_lengths': episode_queue_lengths,
        'episode_throughputs_per_minute': episode_throughputs_per_minute
    }


# ============================================================================
# 主程序
# ============================================================================

if __name__ == "__main__":
    setup_logging(log_file='lane_decomposed_55_training_optimized.log')

    SEED = 43
    USE_AMP = True  # 启用混合精度训练

    set_random_seeds(SEED)

    env = LaneDecomposedEnv(seed=SEED, seq_len=50)

    try:
        logger.info("开始5x5路网车道分解训练（优化版）...")

        results, training_info = train_lane_decomposed(
            env,
            episodes=200,
            initial_training=50,
            eval_interval=10,
            max_steps=7200,
            eval_episodes=1,
            model_dir="models/55_lane_decomposed_qmix_optimized",
            seed=SEED,
            use_amp=USE_AMP
        )

        # 保存结果
        np.savez('55_lane_decomposed_qmix_optimized_training_metrics.npz',
                 rewards=np.array(training_info['episode_rewards']),
                 high_rewards=np.array(training_info['high_rewards']),
                 low_rewards=np.array(training_info['low_rewards']),
                 travel_times=np.array(training_info['travel_times']),
                 wait_times=np.array(training_info['wait_times']),
                 throughputs=np.array(training_info['throughputs']),
                 alpha_fixed=np.array(training_info['alpha_fixed_history']),
                 alpha_var=np.array(training_info['alpha_var_history']),
                 alpha_interact=np.array(training_info['alpha_interact_history']),
                 queue_lengths=np.array(training_info['queue_lengths']),
                 throughputs_per_minute=np.array(training_info['throughputs_per_minute']),
                 team_rewards=np.array(training_info['team_rewards']),
                 episode_times=np.array(training_info['episode_times']),
                 high_epsilons=np.array(training_info['high_epsilons']),
                 low_epsilons=np.array(training_info['low_epsilons']),
                 seed=SEED
                 )

        print(f"\n{'=' * 60}")
        print("5x5路网车道分解训练完成（优化版）")
        print(f"{'=' * 60}")
        print(f"总评估次数: {len(results)}")

        print("\n评估结果趋势:")
        print("回合\t平均奖励\tTravelTime\tWaitTime\tThroughput")
        for result in results:
            print(f"{result['episode']}\t{result['avg_reward']:.2f}\t"
                  f"{result['avg_travel_time']:.2f}\t\t{result['avg_wait_time']:.2f}\t\t"
                  f"{result['avg_throughput']:.0f}")

    except KeyboardInterrupt:
        logger.info("\n训练被用户中断")
    except Exception as e:
        logger.error(f"训练错误: {e}")
        logger.error(f"错误追踪: {traceback.format_exc()}")
    finally:
        if 'env' in locals():
            env.close()
