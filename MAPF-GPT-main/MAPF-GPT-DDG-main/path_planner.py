"""
MAPF-GPT 路径规划器
提供独立的路径规划接口，将多机器人路径规划逻辑封装为可复用的函数。
"""

import os
import json
from datetime import datetime
import numpy as np
from typing import List, Dict, Tuple, Optional
from map_loader import WarehouseMap
from gpt.inference import MAPFGPTInference, MAPFGPTInferenceConfig
from gpt_gated.inference import MAPFGPTInference as MAPFGPTInferenceGated


def save_failed_task(robots: List[Dict], current_positions: List[Tuple[int, int]], 
                     step: int, reason: str, output_dir: str = "failed_tasks"):
    """
    保存 LaCAM 求解失败时的任务信息
    
    参数:
    - robots: 机器人列表（包含目标位置等信息）
    - current_positions: 当前位置列表
    - step: 失败发生的步数
    - reason: 失败原因
    - output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{output_dir}/failed_task_{timestamp}.json"
    
    task_data = {
        "timestamp": timestamp,
        "failure_step": step,
        "reason": reason,
        "num_robots": len(robots),
        "robots": []
    }
    
    for i, (robot, pos) in enumerate(zip(robots, current_positions)):
        robot_info = {
            "id": robot.get('id', i),
            "current_pos": list(pos),
            "target_pos": list(robot['target_pos']),
            "assigned_station": list(robot.get('assigned_station', [])) if robot.get('assigned_station') else None
        }
        task_data["robots"].append(robot_info)
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(task_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 失败任务已保存到: {filename}")
    return filename


class MapfObservationAdapter:
    """
    将仓储场景中的机器人位置和地图数据转换为 MAPF-GPT 期望的观测格式。

    生成的观测包含以下字段：
        - global_xy: 当前坐标 (row, col) - 元组格式，已加上 padding 偏移
        - global_target_xy: 目标坐标 (row, col) - 元组格式，已加上 padding 偏移
        - global_obstacles: 全局障碍矩阵 (numpy.int32)，包含边界 padding
    
    关键修正：
        所有机器人共享同一份障碍物矩阵，这是 MAPF-GPT 的设计要求。
        ObservationGenerator 在初始化时只使用第一个机器人的 global_obstacles，
        因此所有机器人的障碍物矩阵必须一致。
    """

    def __init__(self, warehouse_map: WarehouseMap, cost2go_radius: int = 5):
        self.warehouse_map = warehouse_map
        self.cost2go_radius = cost2go_radius
        self.global_obstacles = self._build_global_obstacles_with_padding()

    def _build_global_obstacles_with_padding(self) -> np.ndarray:
        """
        构造带 padding 的全局障碍矩阵，确保 cost2go 预计算能覆盖所有坐标。
        
        在原地图四周增加 cost2go_radius 层障碍物，模拟 POGEMA 的边界处理。
        """
        original_height = self.warehouse_map.height
        original_width = self.warehouse_map.width
        padding = self.cost2go_radius
        
        # 创建带 padding 的障碍矩阵
        padded_height = original_height + 2 * padding
        padded_width = original_width + 2 * padding
        obstacles = np.ones((padded_height, padded_width), dtype=np.int32)  # 默认全为障碍
        
        # 将原地图内容复制到中心区域
        for r in range(original_height):
            for c in range(original_width):
                padded_r = r + padding
                padded_c = c + padding
                if self.warehouse_map.grid[r][c] == '@':
                    obstacles[padded_r, padded_c] = 1  # 墙壁
                else:
                    obstacles[padded_r, padded_c] = 0  # 可通行
        
        return obstacles

    def make_unified_obstacles(
        self,
        dynamic_obstacles: List[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """
        创建统一的障碍物矩阵，所有机器人共享。
        
        关键：MAPF-GPT 的 ObservationGenerator 只在初始化时使用第一个机器人的
        global_obstacles，因此所有机器人必须使用相同的障碍物矩阵。
        
        动态障碍物（如空闲机器人）会被添加到障碍物矩阵中。
        拣选站不再作为障碍物处理，让模型自己学习避让。
        """
        obstacles = self.global_obstacles.copy()
        
        # 添加动态障碍物（空闲机器人作为静态墙壁）
        if dynamic_obstacles:
            for obs_pos in dynamic_obstacles:
                padded_r = int(obs_pos[0]) + self.cost2go_radius
                padded_c = int(obs_pos[1]) + self.cost2go_radius
                obstacles[padded_r, padded_c] = 1  # 标记为障碍物
        
        return obstacles

    def make_observations(
        self,
        robots: List[Dict],
        current_positions: List[Tuple[int, int]] = None,
        dynamic_obstacles: List[Tuple[int, int]] = None,
        all_picking_stations: List[Tuple[int, int]] = None,
    ) -> List[Dict]:
        """
        根据机器人当前坐标与目标坐标生成观测列表。

        参数:
            robots: 机器人信息列表（需包含 'start_pos' 与 'target_pos'）
            current_positions: 当前坐标，如果为空则默认使用 start_pos
            dynamic_obstacles: 动态障碍物位置列表（例如空闲机器人的位置）
            all_picking_stations: 所有拣选站位置列表（目前不再使用，保留参数兼容性）

        返回:
            List[Dict]: 每个机器人对应一个观测字典
            
        重要修正：
            所有机器人使用相同的 global_obstacles 矩阵，这是 MAPF-GPT 的设计要求。
            之前为每个机器人创建不同障碍物矩阵的做法是错误的。
        """
        if current_positions is None:
            current_positions = [robot["start_pos"] for robot in robots]

        # 创建统一的障碍物矩阵（所有机器人共享）
        unified_obstacles = self.make_unified_obstacles(dynamic_obstacles)
        
        observations = []
        for pos, robot in zip(current_positions, robots):
            # 将原始坐标加上 padding 偏移
            padded_xy = (int(pos[0]) + self.cost2go_radius, int(pos[1]) + self.cost2go_radius)
            padded_target = (
                int(robot["target_pos"][0]) + self.cost2go_radius,
                int(robot["target_pos"][1]) + self.cost2go_radius
            )
            
            obs = {
                "global_xy": padded_xy,
                "global_target_xy": padded_target,
                "global_obstacles": unified_obstacles,  # 所有机器人共享同一障碍物矩阵
            }
            observations.append(obs)
        return observations


class PathPlanningResult:
    """路径规划结果"""
    def __init__(self, success: bool, paths: List[List[Tuple[int, int]]], 
                 steps: int, final_positions: List[Tuple[int, int]],
                 lacam_calls: int = 0, total_model_steps: int = 0,
                 lacam_failed: bool = False, step_types: List[str] = None):
        self.success = success  # 是否所有机器人都到达目标
        self.paths = paths  # 每个机器人的完整路径
        self.steps = steps  # 实际使用的步数
        self.final_positions = final_positions  # 最终位置
        self.lacam_calls = lacam_calls  # LaCAM 保底调用次数
        self.total_model_steps = total_model_steps  # MAPF-GPT 总规划步数
        self.lacam_failed = lacam_failed  # LaCAM 是否求解失败
        # 每一步的类型：'mapf_gpt' 或 'lacam'
        self.step_types = step_types if step_types is not None else []
        # 计算 MAPF-GPT 成功步数
        self.mapf_gpt_success_steps = total_model_steps - lacam_calls


class MAPFGPTPlanner:
    """MAPF-GPT 路径规划器"""
    
    MOVE_DELTAS = {
        0: (0, 0),   # stay
        1: (-1, 0),  # up
        2: (1, 0),   # down
        3: (0, -1),  # left
        4: (0, 1),   # right
    }
    
    ACTION_NAMES = {
        0: "原地",
        1: "上",
        2: "下", 
        3: "左",
        4: "右"
    }
    
    def __init__(self, warehouse: WarehouseMap, model_path: str = 'hf_weights/model-2M-DDG.pt', 
                 device: str = 'cuda'):
        """
        初始化路径规划器
        
        参数:
        - warehouse: 仓库地图
        - model_path: 模型权重路径
        - device: 推理设备
        """
        self.warehouse = warehouse
        self.adapter = MapfObservationAdapter(warehouse)
        self.model_path = model_path
        self.device = device
        self.algo = None
    
    def _initialize_model(self, num_agents: int):
        """初始化 MAPF-GPT 模型
        
        注意：num_agents 参数在这里不传给 MAPFGPTInferenceConfig！
        MAPFGPTInferenceConfig.num_agents 的含义是"观测中包含的周围智能体数量"，
        默认值 13 是模型训练时使用的值，不应该修改。
        
        实际的机器人数量由 observations 列表的长度决定。
        """
        if self.algo is None:
            inference_cfg = MAPFGPTInferenceConfig(
                path_to_weights=self.model_path,
                device=self.device,
                # num_agents 保持默认值 13，不要传入实际机器人数量！
            )
            # 根据模型名称自动选择是否使用门控版本
            if 'GATED' in self.model_path.upper():
                self.algo = MAPFGPTInferenceGated(inference_cfg)
            else:
                self.algo = MAPFGPTInference(inference_cfg)
        self.algo.reset_states()
    
    def _apply_actions(self, positions: List[Tuple[int, int]], 
                      actions: List[int]) -> Tuple[List[Tuple[int, int]], bool]:
        """
        根据模型输出更新机器人坐标
        
        返回:
        - updated_positions: 更新后的位置列表
        - has_invalid_action: 是否有无效动作（撞墙或越界）
        """
        updated_positions = []
        has_invalid_action = False
        
        for pos, action in zip(positions, actions):
            dr, dc = self.MOVE_DELTAS.get(action, (0, 0))
            candidate = (pos[0] + dr, pos[1] + dc)
            
            # 如果是原地不动，不算无效动作
            if action == 0:
                updated_positions.append(pos)
            elif self.warehouse.is_valid_position(candidate):
                updated_positions.append(candidate)
            else:
                # 模型规划了移动动作但位置无效，标记为失败
                has_invalid_action = True
                updated_positions.append(pos)  # 保持原地
        
        return updated_positions, has_invalid_action
    
    def _check_all_reached(self, current_positions: List[Tuple[int, int]], 
                          robots: List[Dict]) -> List[bool]:
        """检查机器人是否到达目标"""
        return [
            pos == tuple(robot["target_pos"])
            for robot, pos in zip(robots, current_positions)
        ]
    
    def _check_conflicts(self, prev_positions: List[Tuple[int, int]], 
                        current_positions: List[Tuple[int, int]],
                        robots: List[Dict] = None,
                        all_picking_stations: List[Tuple[int, int]] = None) -> Tuple[bool, str]:
        """
        检查点冲突和边冲突
        
        参数:
        - prev_positions: 上一步的位置
        - current_positions: 当前步的位置
        - robots: 机器人列表（用于判断拣选站归属）
        - all_picking_stations: 所有拣选站位置列表
        
        返回:
        - (has_conflict, conflict_description): 是否有冲突及描述
        """
        # 检查点冲突（多个机器人在同一位置）
        position_count = {}
        for i, pos in enumerate(current_positions):
            if pos in position_count:
                conflict_robots = position_count[pos] + [i]
                
                # 检查是否在拣选站：如果多个机器人都在拣选站位置，且都以该拣选站为目标，则允许
                if all_picking_stations and pos in all_picking_stations:
                    # 检查所有冲突的机器人是否都以该拣选站为目标
                    if robots:
                        all_targeting_station = True
                        for robot_idx in conflict_robots:
                            if robot_idx < len(robots):
                                robot_station = robots[robot_idx].get('assigned_station')
                                if robot_station != pos:
                                    # 有机器人不以该拣选站为目标，仍然是冲突
                                    all_targeting_station = False
                                    break
                        
                        if all_targeting_station:
                            # 所有机器人都以该拣选站为目标，允许共享，不算冲突
                            position_count[pos] = conflict_robots
                            continue
                
                # 普通位置的点冲突或拣选站但机器人目标不一致
                return True, f"点冲突：机器人 {conflict_robots} 在位置 {pos}"
            position_count[pos] = [i]
        
        # 检查边冲突（两个机器人交换位置）
        for i in range(len(current_positions)):
            for j in range(i + 1, len(current_positions)):
                # 机器人 i: prev_i -> curr_i
                # 机器人 j: prev_j -> curr_j
                # 边冲突：prev_i == curr_j 且 prev_j == curr_i
                if (prev_positions[i] == current_positions[j] and 
                    prev_positions[j] == current_positions[i] and
                    prev_positions[i] != current_positions[i]):  # 确保不是原地不动
                    return True, f"边冲突：机器人 {i} 和 {j} 交换位置 {prev_positions[i]} ↔ {current_positions[j]}"
        
        return False, ""
    
    def _find_alternative_target(self, original_target: Tuple[int, int], 
                                 occupied_targets: set, 
                                 all_picking_stations: List[Tuple[int, int]] = None,
                                 max_radius: int = 5) -> Optional[Tuple[int, int]]:
        """
        为目标冲突的机器人查找附近的替代目标
        
        参数:
        - original_target: 原始目标位置
        - occupied_targets: 已被占用的目标位置集合
        - all_picking_stations: 所有拣选站位置（这些位置不能作为替代目标）
        - max_radius: 最大搜索半径
        
        返回:
        - 替代目标位置，如果找不到则返回 None
        """
        picking_stations_set = set(all_picking_stations) if all_picking_stations else set()
        
        for radius in range(1, max_radius + 1):
            candidates = []
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    if dr == 0 and dc == 0:
                        continue
                    
                    candidate = (original_target[0] + dr, original_target[1] + dc)
                    
                    # 检查候选位置是否有效
                    if (self.warehouse.is_valid_position(candidate) and  # 不是墙壁
                        candidate not in occupied_targets and  # 未被占用
                        candidate not in picking_stations_set):  # 不是拣选站
                        
                        # 计算曼哈顿距离，优先选择更近的位置
                        distance = abs(dr) + abs(dc)
                        candidates.append((distance, candidate))
            
            # 如果找到候选位置，返回最近的一个
            if candidates:
                candidates.sort(key=lambda x: x[0])  # 按距离排序
                return candidates[0][1]
        
        return None
    
    def _lacam_plan_one_step(self, current_positions: List[Tuple[int, int]], 
                            robots: List[Dict],
                            dynamic_obstacles: List[Tuple[int, int]] = None,
                            all_picking_stations: List[Tuple[int, int]] = None,
                            verbose: bool = False) -> Optional[List[int]]:
        """
        使用 LaCAM 算法规划一步
        
        参数:
        - current_positions: 当前机器人位置
        - robots: 机器人列表（包含目标位置和分配的拣选站）
        - dynamic_obstacles: 动态障碍物位置列表（例如空闲机器人的位置）
        - all_picking_stations: 所有拣选站位置列表
        - verbose: 是否打印详细日志
        
        返回:
        - actions: 动作列表 (0-4: 原地/上/下/左/右)，失败时返回 None
        """
        try:
            from lacam.inference import LacamLib
        except ImportError:
            print("❌ LaCAM 模块未找到，无法使用保底规划")
            return None
        
        if verbose:
            print(f"\n[LaCAM] 开始单步规划，机器人数量: {len(robots)}")
            print(f"[LaCAM] 当前机器人位置和目标:")
            for idx, (pos, robot) in enumerate(zip(current_positions, robots)):
                station_info = f" [拣选站: {robot.get('assigned_station', 'N/A')}]" if robot.get('assigned_station') else ""
                print(f"  机器人 {idx}: 位置 {pos} -> 目标 {robot['target_pos']}{station_info}")
        
        # ============ 目标冲突处理 ============
        # 检查是否有多个机器人目标相同，如果有则分配不同的临近目标
        target_count = {}
        for idx, robot in enumerate(robots):
            target = tuple(robot['target_pos'])
            if target not in target_count:
                target_count[target] = []
            target_count[target].append(idx)
        
        # 找出有冲突的目标
        conflicting_targets = {target: indices for target, indices in target_count.items() if len(indices) > 1}
        
        if conflicting_targets:
            print(f"\n⚠️  [LaCAM] 检测到目标冲突（多个机器人以同一位置为目标）:")
            occupied_targets = set()
            target_adjustments = 0
            failed_adjustments = 0
            
            for target, robot_indices in conflicting_targets.items():
                is_station = "（拣选站）" if all_picking_stations and target in all_picking_stations else ""
                print(f"  位置 {target}{is_station}: {len(robot_indices)} 个机器人 {robot_indices}")
                
                # 保留第一个机器人的目标不变
                first_robot_idx = robot_indices[0]
                occupied_targets.add(target)
                if verbose:
                    print(f"    机器人 {first_robot_idx} 保持原目标 {target}")
                
                # 为其他机器人分配替代目标
                for robot_idx in robot_indices[1:]:
                    alternative = self._find_alternative_target(
                        target, 
                        occupied_targets, 
                        all_picking_stations
                    )
                    
                    if alternative:
                        original_target = robots[robot_idx]['target_pos']
                        robots[robot_idx]['target_pos'] = alternative
                        occupied_targets.add(alternative)
                        target_adjustments += 1
                        print(f"    机器人 {robot_idx} 目标调整: {original_target} → {alternative}")
                    else:
                        failed_adjustments += 1
                        print(f"    ⚠️  机器人 {robot_idx} 无法找到替代目标，保持原目标 {target}")
                        print(f"       警告: 这可能导致 LaCAM 求解失败（多个机器人不能有相同终点）")
            
            if verbose:
                print(f"  目标调整统计: 成功 {target_adjustments} 个, 失败 {failed_adjustments} 个")
        elif verbose:
            print(f"[LaCAM] 未检测到目标冲突，所有机器人目标唯一")
        
        # ============ 构造地图内容（movingai 格式）============
        obstacles = self.warehouse.grid
        height = self.warehouse.height
        width = self.warehouse.width
        
        # 收集所有机器人的拣选站位置（用于判断哪些拣选站不应该被阻挡）
        robot_stations = set()
        for robot in robots:
            if 'assigned_station' in robot:
                robot_stations.add(robot['assigned_station'])
        
        # 创建地图副本，添加动态障碍物和其他拣选站障碍物
        map_rows = []
        for r, row in enumerate(obstacles):
            row_chars = []
            for c, cell in enumerate(row):
                pos = (r, c)
                # 检查是否为动态障碍物位置
                if dynamic_obstacles and pos in dynamic_obstacles:
                    row_chars.append('@')  # 将动态障碍物标记为墙
                # 检查是否为拣选站，且不是任何活跃机器人的拣选站
                elif all_picking_stations and pos in all_picking_stations and pos not in robot_stations:
                    row_chars.append('@')  # 将其他拣选站标记为墙
                else:
                    row_chars.append('@' if cell == '@' else '.')
            map_rows.append(''.join(row_chars))
        
        map_file_content = f"type octile\nheight {height}\nwidth {width}\nmap\n"
        map_file_content += '\n'.join(map_rows)
        
        # 构造场景内容（任务列表）
        task_file_content = "version 1\n"
        for idx, (pos, robot) in enumerate(zip(current_positions, robots)):
            target = robot['target_pos']
            # 格式：agent_id map_name height width start_col start_row goal_col goal_row optimal_length
            task_line = f"{idx}\ttmp.map\t{height}\t{width}\t{pos[1]}\t{pos[0]}\t{target[1]}\t{target[0]}\t1\n"
            task_file_content += task_line
        
        # 调用 LaCAM 求解器（不传递拣选站参数）
        lacam_lib_path = os.path.join(os.path.dirname(__file__), 'lacam', 'liblacam.so')
        if not os.path.exists(lacam_lib_path):
            print(f"❌ [LaCAM] 库文件不存在: {lacam_lib_path}")
            return None
        
        if verbose:
            print(f"[LaCAM] 调用求解器，超时设置: [1.0s, 5.0s]")
            print(f"[LaCAM] 地图尺寸: {height}x{width}")
            if dynamic_obstacles:
                print(f"[LaCAM] 动态障碍物数量: {len(dynamic_obstacles)}")
            if robot_stations:
                print(f"[LaCAM] 活跃机器人拣选站: {robot_stations}")
        
        try:
            lacam_lib = LacamLib(lacam_lib_path)
            timeouts = [1.0, 5.0]  # LaCAM 会规划完整路径，但我们只取第一步
            
            if verbose:
                print(f"[LaCAM] 开始求解...")
            
            solved, result_str = lacam_lib.run_lacam(
                map_file_content, 
                task_file_content, 
                len(robots), 
                timeouts
            )
            
            if not solved or result_str is None:
                print(f"❌ [LaCAM] 求解失败")
                print(f"   可能原因:")
                print(f"   1. 超时（1.0s 或 5.0s 内无法找到解）")
                print(f"   2. 多个机器人仍有相同目标（替代目标分配失败）")
                print(f"   3. 地图过于复杂，LaCAM 无法求解")
                if verbose:
                    print(f"   当前机器人数量: {len(robots)}")
                    print(f"   当前目标列表: {[tuple(r['target_pos']) for r in robots]}")
                return None
            
            if verbose:
                print(f"✓ [LaCAM] 求解成功，解析路径...")
            
            # 解析 LaCAM 返回的路径
            paths = self._parse_lacam_result(result_str)
            if paths is None or len(paths) != len(robots):
                print(f"❌ [LaCAM] 路径解析失败")
                print(f"   期望路径数量: {len(robots)}, 实际解析数量: {len(paths) if paths else 0}")
                return None
            
            # 提取第一步动作
            actions = []
            for i, path in enumerate(paths):
                if len(path) < 2:
                    actions.append(0)  # 原地不动
                else:
                    # 计算从当前位置到下一步的动作
                    curr = current_positions[i]
                    next_pos = path[1]  # path[0] 是当前位置
                    dr = next_pos[0] - curr[0]
                    dc = next_pos[1] - curr[1]
                    
                    # 映射到动作 ID
                    if (dr, dc) == (0, 0):
                        actions.append(0)  # stay
                    elif (dr, dc) == (-1, 0):
                        actions.append(1)  # up
                    elif (dr, dc) == (1, 0):
                        actions.append(2)  # down
                    elif (dr, dc) == (0, -1):
                        actions.append(3)  # left
                    elif (dr, dc) == (0, 1):
                        actions.append(4)  # right
                    else:
                        actions.append(0)  # 无效动作，原地不动
            
            return actions
            
        except Exception as e:
            print(f"❌ [LaCAM] 调用出错: {e}")
            import traceback
            if verbose:
                print(f"   详细错误信息:")
                traceback.print_exc()
            return None
    
    def _parse_lacam_result(self, result_str: str) -> Optional[List[List[Tuple[int, int]]]]:
        """
        解析 LaCAM 返回的路径字符串
        
        格式: 每行代表一个时间步，用 | 分隔不同机器人，每个位置为 row,col
        例如: "5,3|7,8|2,1\n5,4|7,9|2,2\n..."
        
        返回: 每个机器人的路径列表 [[agent0_path], [agent1_path], ...]
        """
        try:
            lines = result_str.strip().split('\n')
            agent_paths = None
            
            for line in lines:
                positions = [tuple(map(int, item.split(','))) for item in line.strip().split('|') if item]
                if len(positions) == 0:
                    continue
                
                if agent_paths is None:
                    agent_paths = [[] for _ in range(len(positions))]
                
                for i, pos in enumerate(positions):
                    # LaCAM 返回格式是 (col, row)，需要反转为 (row, col)
                    agent_paths[i].append((pos[1], pos[0]))
            
            return agent_paths
        except Exception as e:
            print(f"解析 LaCAM 结果失败: {e}")
            return None
    
    def plan_paths(self, robots: List[Dict], max_steps: int = 64, 
                   verbose: bool = True, visualizer=None, 
                   dynamic_obstacles: List[Tuple[int, int]] = None,
                   all_picking_stations: List[Tuple[int, int]] = None,
                   early_stop_on_arrival: bool = False) -> PathPlanningResult:
        """
        执行多机器人路径规划
        
        参数:
        - robots: 机器人列表，每个包含 'start_pos' 和 'target_pos'
        - max_steps: 最大规划步数
        - verbose: 是否打印详细日志
        - dynamic_obstacles: 动态障碍物位置列表（例如空闲机器人的位置）
        - all_picking_stations: 所有拣选站位置列表
        - early_stop_on_arrival: 是否在任意机器人到达目标后立即停止规划（默认 False）
        
        返回:
        - PathPlanningResult: 规划结果
        """
        if not robots:
            return PathPlanningResult(True, [], 0, [], 0, 0, step_types=[])
        
        # 初始化模型
        self._initialize_model(len(robots))
        
        # 初始化位置和路径
        current_positions = [robot["start_pos"] for robot in robots]
        paths = [[pos] for pos in current_positions]
        finished = [False] * len(robots)
        
        model_total_steps = 0
        model_failure_steps = 0
        lacam_calls = 0  # 统计 LaCAM 调用次数
        step_types = []  # 记录每一步的类型：'mapf_gpt' 或 'lacam'

        # 分析目标冲突情况
        target_count = {}
        for idx, robot in enumerate(robots):
            target = tuple(robot['target_pos'])
            if target not in target_count:
                target_count[target] = []
            target_count[target].append(idx)
        conflicting_targets = {target: indices for target, indices in target_count.items() if len(indices) > 1}

        if verbose:
            print(f"\n{'='*60}")
            print(f"开始路径规划（使用 MAPF-GPT 算法）")
            print(f"{'='*60}")
            print(f"机器人数量: {len(robots)}, 最大步数: {max_steps}")
            print(f"\n机器人目标列表:")
            for i, robot in enumerate(robots):
                station_info = f" [拣选站: {robot.get('assigned_station', 'N/A')}]" if robot.get('assigned_station') else ""
                print(f"  机器人 {i}: {robot['start_pos']} -> {robot['target_pos']}{station_info}")
            
            if conflicting_targets:
                print(f"\n⚠️  检测到目标冲突（多个机器人以同一位置为目标）:")
                for target, robot_indices in conflicting_targets.items():
                    is_station = "（拣选站）" if all_picking_stations and target in all_picking_stations else ""
                    print(f"  位置 {target}{is_station}: {len(robot_indices)} 个机器人 {robot_indices}")
                print(f"  注意: MAPF-GPT 允许拣选站共享，但普通位置冲突会触发 LaCAM 保底")
            
            if dynamic_obstacles:
                print(f"\n动态障碍物（空闲机器人）位置: {dynamic_obstacles}")
            if all_picking_stations:
                print(f"\n拣选站位置: {all_picking_stations}")
                print(f"  (每个机器人只能通过自己的拣选站)")
            print(f"{'='*60}\n")
        
        # 执行规划循环
        for step in range(1, max_steps + 1):
            # 保存上一步位置用于冲突检测
            prev_positions = current_positions.copy()
            
            # 生成观测（包含动态障碍物和拣选站障碍物）
            observations = self.adapter.make_observations(robots, current_positions, dynamic_obstacles, all_picking_stations)
            
            # 模型推理
            model_total_steps += 1
            actions = self.algo.act(observations)
            
            if verbose:
                print(f"\n[步骤 {step}] MAPF-GPT 规划:")
                for idx, action in enumerate(actions):
                    action_name = self.ACTION_NAMES.get(action, f"未知({action})")
                    print(f"  机器人 {idx}: {action_name}")
            
            # 应用动作
            current_positions, has_invalid_action = self._apply_actions(current_positions, actions)
            
            # 检查是否有无效动作（撞墙）
            if has_invalid_action:
                model_failure_steps += 1
                lacam_calls += 1  # 统计 LaCAM 调用
                print(f"\n❌ [步骤 {step}] MAPF-GPT 检测到无效动作（机器人尝试移动到墙或无效位置）！")
                print(f"🔄 切换到 LaCAM 保底算法（第 {lacam_calls} 次调用）...")
                
                # 撤销这一步的规划结果，恢复到上一步位置
                current_positions = prev_positions.copy()
                
                # 调用 LaCAM 进行单步规划（传入动态障碍物和拣选站信息）
                lacam_actions = self._lacam_plan_one_step(current_positions, robots, dynamic_obstacles, all_picking_stations, verbose=verbose)
                
                if lacam_actions is None:
                    print(f"❌ [步骤 {step}] LaCAM 保底规划失败，无法继续。")
                    print(f"   失败原因: LaCAM 求解器返回 None（可能是超时或无法找到解）")
                    print(f"   当前步数: {step - 1}, LaCAM 调用次数: {lacam_calls}")
                    # 保存失败的任务信息
                    save_failed_task(robots, prev_positions, step, 
                                    "LaCAM 求解失败（无效动作触发）")
                    return PathPlanningResult(False, paths, step - 1, prev_positions, lacam_calls, model_total_steps, lacam_failed=True, step_types=step_types)
                
                if verbose:
                    print(f"✓ [步骤 {step}] LaCAM 保底规划成功，动作:")
                    for idx, action in enumerate(lacam_actions):
                        action_name = self.ACTION_NAMES.get(action, f"未知({action})")
                        print(f"  机器人 {idx}: {action_name}")
                
                # 应用 LaCAM 的动作
                current_positions, _ = self._apply_actions(current_positions, lacam_actions)
            
            # 检查冲突
            has_conflict, conflict_desc = self._check_conflicts(prev_positions, current_positions, robots, all_picking_stations)
            if has_conflict:
                model_failure_steps += 1
                lacam_calls += 1  # 统计 LaCAM 调用
                print(f"\n❌ [步骤 {step}] MAPF-GPT 检测到冲突！{conflict_desc}")
                print(f"🔄 切换到 LaCAM 保底算法（第 {lacam_calls} 次调用）...")
                
                # 撤销这一步的规划结果，恢复到上一步位置
                current_positions = prev_positions.copy()
                
                # 调用 LaCAM 进行单步规划（传入动态障碍物和拣选站信息）
                lacam_actions = self._lacam_plan_one_step(current_positions, robots, dynamic_obstacles, all_picking_stations, verbose=verbose)
                
                if lacam_actions is None:
                    print(f"❌ [步骤 {step}] LaCAM 保底规划失败，无法继续。")
                    print(f"   失败原因: LaCAM 求解器返回 None（可能是超时或无法找到解）")
                    print(f"   当前步数: {step - 1}, LaCAM 调用次数: {lacam_calls}")
                    # 保存失败的任务信息
                    save_failed_task(robots, prev_positions, step, 
                                    f"LaCAM 求解失败（冲突触发: {conflict_desc}）")
                    return PathPlanningResult(False, paths, step - 1, prev_positions, lacam_calls, model_total_steps, lacam_failed=True, step_types=step_types)
                
                if verbose:
                    print(f"✓ [步骤 {step}] LaCAM 保底规划成功，动作:")
                    for idx, action in enumerate(lacam_actions):
                        action_name = self.ACTION_NAMES.get(action, f"未知({action})")
                        print(f"  机器人 {idx}: {action_name}")
                
                # 应用 LaCAM 的动作
                current_positions, _ = self._apply_actions(current_positions, lacam_actions)
                
                # 再次检查冲突（理论上 LaCAM 不应产生冲突）
                has_conflict_after_lacam, conflict_desc_lacam = self._check_conflicts(prev_positions, current_positions, robots, all_picking_stations)
                if has_conflict_after_lacam:
                    print(f"❌ [步骤 {step}] LaCAM 规划后仍有冲突！{conflict_desc_lacam}")
                    print(f"   规划终止。当前步数: {step - 1}, LaCAM 调用次数: {lacam_calls}")
                    # 保存失败的任务信息
                    save_failed_task(robots, prev_positions, step, 
                                    f"LaCAM 规划后仍有冲突: {conflict_desc_lacam}")
                    return PathPlanningResult(False, paths, step - 1, prev_positions, lacam_calls, model_total_steps, lacam_failed=True, step_types=step_types)
            
            # 记录这一步的类型（在记录路径之前）
            if has_invalid_action or has_conflict:
                step_types.append('lacam')
            else:
                step_types.append('mapf_gpt')
            
            # 记录路径，仅对尚未完成的机器人追加
            for idx, (path, pos) in enumerate(zip(paths, current_positions)):
                if not finished[idx]:
                    path.append(pos)
            
            # 检查完成条件
            reached = self._check_all_reached(current_positions, robots)
            
            if verbose:
                print("当前状态:")
                for i, (pos, done) in enumerate(zip(current_positions, reached)):
                    status = "✓ 已到达" if done else "→ 进行中"
                    print(f"  机器人 {i}: {pos} {status}")
            
            # 更新完成状态，避免后续继续增长路径
            for idx, done in enumerate(reached):
                if done:
                    finished[idx] = True
            
            # 如果提供了 visualizer，更新实时显示
            if visualizer is not None:
                visualizer.update_robots(current_positions)
            
            # 早停机制：只有活跃机器人（起点 != 目标）到达目标后才触发早停
            # 空闲机器人（起点 = 目标）不应触发早停
            if early_stop_on_arrival:
                # 只考虑活跃机器人（起点 != 目标）
                active_arrived = [
                    i for i, (done, robot) in enumerate(zip(reached, robots))
                    if done and robot['start_pos'] != robot['target_pos']
                ]
                if active_arrived:
                    print(f"\n{'='*60}")
                    print(f"⚡ 早停触发！活跃机器人 {active_arrived} 在第 {step} 步到达目标")
                    print(f"   停止当前规划，准备触发重规划")
                    print(f"{'='*60}")
                    if model_total_steps:
                        success_steps = model_total_steps - model_failure_steps
                        ratio = success_steps / model_total_steps
                        print(f"算法统计:")
                        print(f"  MAPF-GPT 规划步数: {model_total_steps}")
                        print(f"  MAPF-GPT 成功步数: {success_steps}")
                        print(f"  MAPF-GPT 成功率: {ratio:.2%}")
                        if lacam_calls > 0:
                            print(f"  LaCAM 保底调用: {lacam_calls} 次")
                    return PathPlanningResult(True, paths, step, current_positions, lacam_calls, model_total_steps, step_types=step_types)
            
            if all(reached):
                print(f"\n{'='*60}")
                print(f"✓ 规划成功！所有机器人在 {step} 步内到达目标")
                print(f"{'='*60}")
                if model_total_steps:
                    success_steps = model_total_steps - model_failure_steps
                    ratio = success_steps / model_total_steps
                    print(f"算法统计:")
                    print(f"  MAPF-GPT 规划步数: {model_total_steps}")
                    print(f"  MAPF-GPT 成功步数: {success_steps}")
                    print(f"  MAPF-GPT 成功率: {ratio:.2%}")
                    if lacam_calls > 0:
                        print(f"  LaCAM 保底调用: {lacam_calls} 次")
                return PathPlanningResult(True, paths, step, current_positions, lacam_calls, model_total_steps)
        
        # 超出最大步数
        print(f"\n{'='*60}")
        print(f"✗ 规划失败：未能在 {max_steps} 步内让所有机器人到达目标")
        print(f"{'='*60}")
        if model_total_steps:
            success_steps = model_total_steps - model_failure_steps
            ratio = success_steps / model_total_steps
            print(f"算法统计:")
            print(f"  MAPF-GPT 规划步数: {model_total_steps}")
            print(f"  MAPF-GPT 成功步数: {success_steps}")
            print(f"  MAPF-GPT 成功率: {ratio:.2%}")
            if lacam_calls > 0:
                print(f"  LaCAM 保底调用: {lacam_calls} 次")
        
        # 显示未完成的机器人
        reached = self._check_all_reached(current_positions, robots)
        unfinished = [i for i, done in enumerate(reached) if not done]
        if unfinished:
            print(f"\n未完成任务的机器人: {unfinished}")
            for i in unfinished:
                robot = robots[i]
                print(f"  机器人 {i}: 当前位置 {current_positions[i]}, 目标 {robot['target_pos']}")
        
        return PathPlanningResult(False, paths, max_steps, current_positions, lacam_calls, model_total_steps, step_types=step_types)


def plan_robot_paths(warehouse: WarehouseMap, robots: List[Dict], 
                    model_path: str = 'hf_weights/model-2M-DDG.pt',
                    device: str = 'cuda', max_steps: int = 64,
                    verbose: bool = True, visualizer=None) -> PathPlanningResult:
    """
    便捷的路径规划函数接口
    
    参数:
    - warehouse: 仓库地图
    - robots: 机器人列表
    - model_path: 模型权重路径
    - device: 推理设备
    - max_steps: 最大规划步数
    - verbose: 是否打印详细日志
    - visualizer: 可视化器实例，用于实时展示（可选）
    
    返回:
    - PathPlanningResult: 规划结果
    """
    planner = MAPFGPTPlanner(warehouse, model_path, device)
    return planner.plan_paths(robots, max_steps, verbose, visualizer)
