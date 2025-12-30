"""
仓储任务管理器
负责管理机器人状态、任务流程和触发式路径重规划
"""

from enum import Enum
from typing import List, Dict, Tuple, Optional
from collections import deque


class RobotState(Enum):
    """机器人状态"""
    IDLE = "idle"                      # 空闲（无订单）
    TO_SHELF_PICKUP = "to_shelf_pickup"     # 前往货舱取货
    TO_STATION = "to_station"          # 前往拣选站送货
    TO_SHELF_RETURN = "to_shelf_return"    # 返回货舱归还
    COMPLETED = "completed"            # 已完成订单


class WarehouseTaskManager:
    """仓储任务管理器"""
    
    def __init__(self, robots: List[Dict], warehouse, order_queue: deque = None):
        """
        初始化任务管理器
        
        参数:
        - robots: 机器人列表（已分配拣选站）
        - warehouse: 仓库地图对象
        - order_queue: 订单队列（可选，用于FIFO分配）
        """
        self.robots = robots
        self.warehouse = warehouse
        self.order_queue = order_queue if order_queue is not None else deque()
        self.completed_orders = []  # 已完成的订单列表
        self.picking_stations = [(s['row'], s['col']) for s in warehouse.picking_stations]  # 拣选站位置列表
        self._initialize_robot_states()
    
    def _initialize_robot_states(self):
        """初始化所有机器人的状态和目标"""
        # 初始化所有机器人的基本属性
        for robot in self.robots:
            robot['completed_order_count'] = 0
            robot['current_pos'] = robot['start_pos']
            robot['state'] = RobotState.IDLE  # 先设置为空闲状态
            robot['assigned_order'] = None
            robot['target_pos'] = None
            robot['total_path_length'] = 0  # 追踪机器人总移动距离
        
        # 从队列中分配初始订单
        for robot in self.robots:
            if self.order_queue:
                # 从队列取出订单分配给机器人
                order = self.order_queue.popleft()
                self._assign_order_to_robot(robot, order)
            # 如果没有订单，保持 IDLE 状态（上面已设置）
    
    def _select_least_busy_station(self) -> Tuple[int, int]:
        """
        选择当前活跃机器人数量最少的拣选站
        
        返回:
        - 拣选站位置 (row, col)
        """
        # 统计每个拣选站当前的活跃机器人数量
        station_counts = {}
        for station_pos in self.picking_stations:
            station_counts[station_pos] = 0
        
        # 遍历所有活跃机器人（正在执行订单的）
        for robot in self.robots:
            # 安全检查：确保机器人有 state 属性
            robot_state = robot.get('state')
            if robot_state and robot_state != RobotState.IDLE and robot_state != RobotState.COMPLETED:
                assigned_station = robot.get('assigned_station')
                if assigned_station and assigned_station in station_counts:
                    station_counts[assigned_station] += 1
        
        # 选择机器人数量最少的拣选站（如果有多个相同，随机选择）
        min_count = min(station_counts.values())
        least_busy_stations = [station for station, count in station_counts.items() if count == min_count]
        
        import random
        selected_station = random.choice(least_busy_stations)
        
        return selected_station
    
    def _assign_order_to_robot(self, robot: Dict, order: Dict):
        """
        将订单分配给机器人，并动态分配拣选站
        
        参数:
        - robot: 机器人
        - order: 订单
        """
        # 动态选择当前最空闲的拣选站
        selected_station = self._select_least_busy_station()
        robot['assigned_station'] = selected_station
        
        # 更新 station_index（用于显示）
        if selected_station in self.picking_stations:
            robot['station_index'] = self.picking_stations.index(selected_station)
        
        robot['assigned_order'] = order
        robot['state'] = RobotState.TO_SHELF_PICKUP
        
        print(f"  机器人 {robot['id']} 被分配到拣选站 {robot.get('station_index', '?')} (位置: {selected_station})")
        
        # 设置第一个目标：货舱位置（订单的第一个item）
        items = order.get('items', [])
        if items:
            first_item = items[0]
            robot['target_pos'] = (first_item['row'], first_item['col'])
            robot['current_item_index'] = 0  # 当前处理的货舱任务索引
        else:
            robot['state'] = RobotState.IDLE
            robot['target_pos'] = None
    
    def get_active_robots(self) -> List[Dict]:
        """获取所有活跃（未完成）的机器人"""
        return [r for r in self.robots if r['state'] != RobotState.COMPLETED and r['state'] != RobotState.IDLE]
    
    def get_idle_robot_positions(self) -> List[Tuple[int, int]]:
        """获取所有空闲/已完成机器人的位置（作为动态障碍物）"""
        idle_robots = [r for r in self.robots if r['state'] == RobotState.COMPLETED or r['state'] == RobotState.IDLE]
        return [r['current_pos'] for r in idle_robots]
    
    def get_current_positions(self, robots_subset: List[Dict] = None) -> List[Tuple[int, int]]:
        """获取机器人当前位置列表"""
        if robots_subset is None:
            robots_subset = self.robots
        return [r['current_pos'] for r in robots_subset]
    
    def get_target_positions(self, robots_subset: List[Dict] = None) -> List[Tuple[int, int]]:
        """获取机器人目标位置列表"""
        if robots_subset is None:
            robots_subset = self.robots
        return [r['target_pos'] for r in robots_subset]
    
    def update_positions(self, robots_subset: List[Dict], new_positions: List[Tuple[int, int]]):
        """更新机器人位置，并追踪路径长度"""
        for robot, new_pos in zip(robots_subset, new_positions):
            old_pos = robot['current_pos']
            # 如果位置发生变化（不是原地等待），增加路径长度
            if old_pos != new_pos:
                robot['total_path_length'] = robot.get('total_path_length', 0) + 1
            robot['current_pos'] = new_pos
    
    def check_arrivals(self, robots_subset: List[Dict]) -> List[Dict]:
        """
        检查哪些机器人到达了目标
        
        返回：到达目标的机器人列表
        """
        arrived = []
        for robot in robots_subset:
            if robot['current_pos'] == robot['target_pos']:
                arrived.append(robot)
        return arrived
    
    def update_robot_state_on_arrival(self, robot: Dict) -> bool:
        """
        机器人到达目标后更新状态
        
        返回：True 表示状态更新成功，False 表示任务完成
        """
        state = robot['state']
        
        if state == RobotState.TO_SHELF_PICKUP:
            # 到达货舱（取货完成）-> 下一步：前往拣选站
            print(f"  机器人 {robot['id']} 到达货舱 {robot['current_pos']}，开始送货")
            robot['state'] = RobotState.TO_STATION
            robot['target_pos'] = robot['assigned_station']
            return True
        
        elif state == RobotState.TO_STATION:
            # 到达拣选站（送货完成）-> 下一步：返回货舱
            print(f"  机器人 {robot['id']} 到达拣选站 {robot['current_pos']}，开始归还")
            robot['state'] = RobotState.TO_SHELF_RETURN
            # 返回到之前取货的货舱
            items = robot['assigned_order'].get('items', [])
            current_item_idx = robot.get('current_item_index', 0)
            if current_item_idx < len(items):
                item = items[current_item_idx]
                robot['target_pos'] = (item['row'], item['col'])
            return True
        
        elif state == RobotState.TO_SHELF_RETURN:
            # 到达货舱（归还完成）-> 检查是否还有更多货舱任务
            print(f"  机器人 {robot['id']} 归还货舱 {robot['current_pos']}")
            
            items = robot['assigned_order'].get('items', [])
            current_item_idx = robot.get('current_item_index', 0)
            
            # 检查是否还有下一个货舱任务
            if current_item_idx + 1 < len(items):
                # 还有更多任务，继续处理下一个
                robot['current_item_index'] = current_item_idx + 1
                robot['state'] = RobotState.TO_SHELF_PICKUP
                next_item = items[current_item_idx + 1]
                robot['target_pos'] = (next_item['row'], next_item['col'])
                print(f"  机器人 {robot['id']} 开始处理下一个货舱任务")
                return True
            else:
                # 当前订单完成
                completed_order = robot['assigned_order']
                self.completed_orders.append(completed_order)
                robot['completed_order_count'] = robot.get('completed_order_count', 0) + 1
                
                order_id = completed_order.get('order_id', '?')
                print(f"  机器人 {robot['id']} 完成订单 {order_id}！")
                
                # 检查订单队列是否还有新订单
                if self.order_queue:
                    # 从队列获取新订单
                    new_order = self.order_queue.popleft()
                    print(f"  机器人 {robot['id']} 从队列获取新订单 {new_order.get('order_id', '?')}")
                    self._assign_order_to_robot(robot, new_order)
                    return True
                else:
                    # 没有新订单，机器人空闲
                    print(f"  机器人 {robot['id']} 无新订单，进入空闲状态")
                    robot['state'] = RobotState.IDLE
                    robot['assigned_order'] = None
                    robot['target_pos'] = None
                    return False
        
        return False
    
    def print_status(self, robots_subset: List[Dict] = None):
        """打印机器人状态"""
        if robots_subset is None:
            robots_subset = self.robots
        
        print("\n当前机器人状态:")
        for robot in robots_subset:
            state_name = robot['state'].value if isinstance(robot['state'], RobotState) else robot['state']
            target = robot.get('target_pos', 'None')
            print(f"  机器人 {robot['id']}: {state_name:20s} | 位置: {robot['current_pos']} | 目标: {target}")

