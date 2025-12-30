import argparse
from collections import deque

from map_loader import WarehouseMap
from visualizer import MapVisualizer
from warehouse_task_manager import WarehouseTaskManager
from path_planner import MAPFGPTPlanner

def create_order_queue(orders):
    """
    创建订单队列（FIFO）
    
    参数:
    - orders: 订单列表
    
    返回:
    - order_queue: 订单队列（deque）
    """
    order_queue = deque()
    for idx, order in enumerate(orders):
        # 为每个订单添加唯一ID
        order['order_id'] = idx
        order_queue.append(order)
    
    print(f"创建订单队列:")
    print(f"  总订单数: {len(order_queue)}")
    for order in list(order_queue)[:5]:  # 只显示前5个
        items = order.get('items', [])
        print(f"  订单 {order['order_id']}: {len(items)} 个货舱任务")
        for item in items[:2]:  # 每个订单只显示前2个任务
            print(f"    - 货舱位置: ({item['row']}, {item['col']})")
    if len(order_queue) > 5:
        print(f"  ... 还有 {len(order_queue) - 5} 个订单")
    
    return order_queue

def assign_robots_to_stations(robots, picking_stations):
    """
    初始化机器人的拣选站分配（初始均衡分配）
    
    注意：这只是初始分配。当机器人获得新订单时，会根据当前拣选站的繁忙程度动态重新分配。
    
    参数:
    - robots: 机器人列表
    - picking_stations: 拣选站列表
    """
    if not picking_stations:
        print("警告：没有可用的拣选站")
        return
    
    num_stations = len(picking_stations)
    
    # 初始均衡分配（只是为了初始化，后续会动态调整）
    for robot in robots:
        station_idx = robot['id'] % num_stations
        station_pos = (picking_stations[station_idx]['row'], picking_stations[station_idx]['col'])
        
        robot['assigned_station'] = station_pos
        robot['station_index'] = station_idx
        
        print(f"机器人 {robot['id']} 初始分配 → 拣选站 {station_idx} (位置: {station_pos})")
    
    # 统计初始分配情况
    station_counts = {}
    for robot in robots:
        station_idx = robot.get('station_index')
        if station_idx is not None:
            station_counts[station_idx] = station_counts.get(station_idx, 0) + 1
    
    print(f"\n初始分配完成（后续会根据拣选站繁忙度动态调整）:")
    for station_idx in range(num_stations):
        count = station_counts.get(station_idx, 0)
        print(f"  拣选站 {station_idx}: {count} 个机器人")

def run_warehouse_simulation(task_manager, warehouse, planner, max_steps=500, visualizer=None):
    """
    运行仓储模拟：执行取货-送货-归还循环，支持触发式重规划
    
    参数:
    - task_manager: 任务管理器
    - warehouse: 仓库地图
    - planner: 路径规划器
    - max_steps: 最长允许的时间步数
    - visualizer: 可视化器（可选）
    """
    print("\n" + "="*60)
    print("开始仓储任务模拟")
    print("="*60)
    
    total_steps = 0
    planning_count = 0
    
    # 统计数据
    stats = {
        'mapf_gpt_complete_success': 0,  # MAPF-GPT 完全成功次数（整个规划过程无需 LaCAM）
        'total_planning_calls': 0,        # 总规划调用次数
        'total_model_steps': 0,           # MAPF-GPT 总规划步数
        'mapf_gpt_success_steps': 0,      # MAPF-GPT 成功步数（无需 LaCAM 的步数）
        'lacam_fallback_steps': 0,        # LaCAM 保底步数
    }
    
    if visualizer is not None:
        visualizer.update_time_step(total_steps)

    # 取消最大步数限制：循环仅由任务完成情况决定何时结束
    while True:
        # 获取所有活跃机器人
        active_robots = task_manager.get_active_robots()
        
        if not active_robots:
            print("\n所有机器人已完成任务！")
            break
        
        planning_count += 1
        print(f"\n{'='*60}")
        print(f"第 {planning_count} 次路径规划 (时间步: {total_steps})")
        print(f"{'='*60}")
        
        # 显示当前状态
        task_manager.print_status(active_robots)
        
        # 获取所有拣选站位置
        all_picking_stations = [(station['row'], station['col']) for station in warehouse.picking_stations]
        
        # ===== 关键改进：将所有机器人加入规划 =====
        # MAPF-GPT 设计上需要感知所有机器人的位置，而不是把空闲机器人当墙壁
        # 空闲机器人的目标设为当前位置（原地等待），这样模型能正确协调避让
        
        all_robots = task_manager.robots  # 所有机器人
        idle_robots = [r for r in all_robots if r['state'].value in ['idle', 'completed']]
        
        print(f"\n规划 {len(all_robots)} 个机器人的路径（{len(active_robots)} 个活跃，{len(idle_robots)} 个空闲）...")
        
        # 构造临时 robots 数据（适配 path_planner 接口）
        # 所有机器人都参与规划，空闲机器人目标设为当前位置
        temp_robots = []
        active_robot_indices = []  # 记录活跃机器人在 temp_robots 中的索引
        
        for robot in all_robots:
            curr_pos = robot['current_pos']
            
            if robot in active_robots:
                # 活跃机器人：使用正常目标
                tgt_pos = robot['target_pos']
                active_robot_indices.append(len(temp_robots))
                print(f"  机器人 {robot['id']}: {curr_pos} -> {tgt_pos} (活跃)")
            else:
                # 空闲机器人：目标设为当前位置（原地等待）
                tgt_pos = curr_pos
                print(f"  机器人 {robot['id']}: {curr_pos} -> {tgt_pos} (空闲，原地等待)")
            
            temp_robots.append({
                'id': robot['id'],
                'start_pos': curr_pos,
                'target_pos': tgt_pos,
                'assigned_station': robot.get('assigned_station')
            })
        
        # 调用路径规划（不再需要 dynamic_obstacles，所有机器人都参与规划）
        # 启用早停机制：任意机器人到达目标后立即停止规划，避免无效计算
        result = planner.plan_paths(
            robots=temp_robots,
            max_steps=64,
            verbose=False,  # 关闭详细日志
            visualizer=None,  # 暂不使用内部可视化
            dynamic_obstacles=None,  # 不再需要，空闲机器人已加入规划
            early_stop_on_arrival=True,  # 早停机制：有机器人到达就停止规划
            all_picking_stations=all_picking_stations  # 所有拣选站位置
        )
        
        # 统计规划结果（步数统计将在执行后根据实际执行步数更新）
        stats['total_planning_calls'] += 1
        if result.lacam_calls == 0:
            stats['mapf_gpt_complete_success'] += 1
        
        if not result.success:
            print(f"\n❌ 路径规划失败！")
            if result.lacam_failed:
                print(f"\n🚨 LaCAM 求解失败，任务信息已保存，程序退出。")
                import sys
                sys.exit(1)
            break
        
        # 提取活跃机器人的路径长度用于显示
        active_path_lengths = [len(result.paths[i]) for i in active_robot_indices]
        print(f"✓ 规划成功，活跃机器人路径长度: {active_path_lengths}")
        if result.lacam_calls > 0:
            print(f"  ⚠️  本次规划调用 LaCAM 保底 {result.lacam_calls} 次")
        
        # 执行路径，直到任意活跃机器人到达目标
        print(f"\n开始执行路径...")
        
        # 只考虑活跃机器人的路径长度
        max_path_len = max(len(result.paths[i]) for i in active_robot_indices) if active_robot_indices else 1
        arrived_robots = []
        executed_steps = 0  # 追踪本次规划实际执行的步数
        
        # 从 step=1 开始，跳过路径的第一个点（起点）
        for step in range(1, max_path_len):
            # 只移动活跃机器人（空闲机器人原地不动，不需要更新）
            new_positions = []
            for idx in active_robot_indices:
                path = result.paths[idx]
                if step < len(path):
                    new_positions.append(path[step])
                else:
                    # 路径已完成，保持在最后位置
                    new_positions.append(path[-1])
            
            # 更新活跃机器人的位置
            task_manager.update_positions(active_robots, new_positions)
            total_steps += 1
            executed_steps += 1  # 记录实际执行的步数
            
            # 检查是否有机器人到达目标
            arrived_this_step = task_manager.check_arrivals(active_robots)
            
            # 先更新到达机器人的状态（在可视化更新之前）
            if arrived_this_step:
                print(f"\n⚡ 第 {step + 1} 步检测到机器人到达:")
                for robot in arrived_this_step:
                    if robot not in arrived_robots:
                        arrived_robots.append(robot)
                        # 立即更新状态，这样可视化时五角星会正确消失
                        task_manager.update_robot_state_on_arrival(robot)
            
            # 可视化更新（此时机器人状态已更新）
            if visualizer is not None:
                all_positions = task_manager.get_current_positions()
                visualizer.update_robots(all_positions)
                visualizer.update_time_step(total_steps)
            
            # 如果有机器人到达，触发重规划
            if arrived_this_step:
                # 触发重规划！
                print(f"\n🔄 触发重新规划！")
                break
        
        # 根据实际执行的步数和类型精确统计（确保统计完全真实）
        stats['total_model_steps'] += executed_steps
        # 使用 step_types 精确统计每一步的类型
        for step_idx in range(executed_steps):
            if step_idx < len(result.step_types):
                if result.step_types[step_idx] == 'mapf_gpt':
                    stats['mapf_gpt_success_steps'] += 1
                else:  # 'lacam'
                    stats['lacam_fallback_steps'] += 1
        
    # 最终统计
    print(f"\n" + "="*60)
    print("仓储任务模拟完成")
    print("="*60)
    print(f"时间步: {total_steps}")
    print(f"规划次数: {planning_count}")
    
    # 订单完成统计
    total_completed = len(task_manager.completed_orders)
    remaining_in_queue = len(task_manager.order_queue)
    print(f"\n订单统计:")
    print(f"  已完成订单: {total_completed}")
    print(f"  队列中剩余: {remaining_in_queue}")
    
    # 机器人统计
    idle_robots = sum(1 for r in task_manager.robots if r['state'].value == 'idle')
    active_robots = len(task_manager.robots) - idle_robots
    print(f"\n机器人统计:")
    print(f"  活跃机器人: {active_robots}")
    print(f"  空闲机器人: {idle_robots}")
    
    # 每个机器人完成的订单数和路径长度
    print(f"\n机器人完成情况:")
    total_path_length_sum = 0
    for robot in task_manager.robots:
        count = robot.get('completed_order_count', 0)
        state = robot['state'].value
        path_length = robot.get('total_path_length', 0)
        total_path_length_sum += path_length
        print(f"  机器人 {robot['id']}: 完成 {count} 个订单, 路径长度 {path_length} (状态: {state})")
    
    print(f"\n路径长度统计:")
    print(f"  所有机器人路径长度总和: {total_path_length_sum}")
    
    # 输出规划成功率统计
    print(f"\n路径规划统计:")
    print(f"  总规划调用次数: {stats['total_planning_calls']}")
    print(f"  MAPF-GPT 完全成功次数: {stats['mapf_gpt_complete_success']} 次（整个规划过程无需 LaCAM）")
    
    print(f"\n按步数统计:")
    print(f"  实际执行总步数: {stats['total_model_steps']}")
    print(f"  MAPF-GPT 成功步数: {stats['mapf_gpt_success_steps']}")
    print(f"  LaCAM 保底步数: {stats['lacam_fallback_steps']}")
    
    if stats['total_model_steps'] > 0:
        step_success_rate = stats['mapf_gpt_success_steps'] / stats['total_model_steps'] * 100
        lacam_rate = stats['lacam_fallback_steps'] / stats['total_model_steps'] * 100
        print(f"\n  ✓ MAPF-GPT 步成功率: {step_success_rate:.2f}%")
        print(f"  ⚠ LaCAM 保底率: {lacam_rate:.2f}%")
    
    if stats['total_planning_calls'] > 0:
        complete_success_rate = stats['mapf_gpt_complete_success'] / stats['total_planning_calls'] * 100
        print(f"\n  参考：MAPF-GPT 完全成功率: {complete_success_rate:.2f}%（整个规划过程无需 LaCAM）")

def main():
    parser = argparse.ArgumentParser(description='仓库多机器人任务模拟')
    parser.add_argument('map_file', nargs='?', default='warehouse_maps/warehouse_map_0.json',
                        help='地图文件路径（默认: warehouse_maps/warehouse_map_0.json）')
    parser.add_argument('-s', '--show', action='store_true', help='显示交互式窗口')
    parser.add_argument('--num-robots', type=int, default=20, help='机器人数量 (默认: 10)')
    parser.add_argument('--device', type=str, default='cuda', help='推理设备: cuda/cpu/mps')
    parser.add_argument('--model', type=str, default='85M', help='模型权重')
    parser.add_argument('--max-steps', type=int, default=500, help='最大时间步数')
    args = parser.parse_args()
    
    print(f"加载地图文件: {args.map_file}")
    
    warehouse = WarehouseMap(args.map_file)
    
    # 获取订单列表并创建订单队列
    orders = warehouse.map_data.get("orders", [])
    print(f"\n加载了 {len(orders)} 个订单")
    
    print(f"\n== 创建订单队列 ==")
    order_queue = create_order_queue(orders)
    
    # 生成机器人起点（不生成终点）
    try:
        robots = warehouse.generate_robots_start_only(args.num_robots)
        print(f"\n成功生成 {len(robots)} 个机器人:")
        for robot in robots:
            print(f"  机器人 {robot['id']}: 起点 {robot['start_pos']}")
    except ValueError as e:
        print(f"生成机器人失败: {e}")
        robots = []
    
    # 分配机器人到拣选站
    if robots:
        picking_stations = warehouse.picking_stations
        print(f"\n== 开始分配拣选站 ==")
        print(f"共有 {len(picking_stations)} 个拣选站:")
        for idx, station in enumerate(picking_stations):
            print(f"  拣选站 {idx}: ({station['row']}, {station['col']})")
        print()
        assign_robots_to_stations(robots, picking_stations)
    
    # 初始化任务管理器
    if robots:
        print(f"\n== 初始化任务管理器 ==")
        print(f"订单队列初始大小: {len(order_queue)}")
        print(f"机器人数量: {len(robots)}")
        print(f"\n初始分配订单（FIFO）:")
        task_manager = WarehouseTaskManager(robots, warehouse, order_queue)
        print(f"\n分配后订单队列剩余: {len(order_queue)}")
        task_manager.print_status()
        
        # 初始化路径规划器
        print(f"\n== 初始化路径规划器 ==")
        planner = MAPFGPTPlanner(
            warehouse=warehouse,
            model_path=f'hf_weights/model-{args.model}.pt',
            device=args.device
        )
        print(f"模型: {args.model}, 设备: {args.device}")
        
        # 创建可视化器（如果需要）
        visualizer = None
        if args.show:
            print(f"\n== 创建可视化器 ==")
            visualizer = MapVisualizer(warehouse, enable_display=True, robots=robots)
        
        # 运行仓储模拟
        run_warehouse_simulation(
            task_manager=task_manager,
            warehouse=warehouse,
            planner=planner,
            max_steps=args.max_steps,
            visualizer=visualizer
        )
        
        # 如果开启可视化，保持窗口
        if args.show and visualizer is not None:
            visualizer.show()
            print("地图展示完成")
    else:
        print("\n没有可用的机器人，跳过任务模拟。")

if __name__ == "__main__":
    main()
