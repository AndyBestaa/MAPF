import os
import random
import json


def generate_warehouse_map(width, height, aisle_width=2, shelf_width=2, shelf_length=4):
    """
    生成类似物流仓储结构的地图
    '.' 表示空地（通道）
    '@' 表示障碍物（边界墙）
    '#' 表示货架
    'P' 表示拣选站
    """
    # 初始化全部为空地
    map_data = [['.' for _ in range(width)] for _ in range(height)]
    
    # 先创建边界墙
    for i in range(height):
        map_data[i][0] = '@'
        map_data[i][width-1] = '@'
    for j in range(width):
        map_data[0][j] = '@'
        map_data[height-1][j] = '@'
    
    # 计算可用空间
    usable_height = height - 2  # 上下各留1个单位的边界
    usable_width = width - 4    # 左右各留2个单位的边界
    
    # 计算货架行数和每行之间的间隔
    shelf_rows = (usable_height) // (shelf_width + aisle_width)
    if shelf_rows <= 0:
        shelf_rows = 1
    
    # 计算上下边界的额外空间，使货架分布更均匀
    extra_space = usable_height - shelf_rows * (shelf_width + aisle_width) + aisle_width
    top_margin = 1 + extra_space // 2
    
    # 创建货架区域
    # 水平货架排列
    for i in range(top_margin, height - 1, aisle_width + shelf_width):
        if i + shelf_width >= height - 1:
            continue
        for j in range(2, width - 2, aisle_width + shelf_length):
            if j + shelf_length >= width - 2:
                continue
            # 创建一个货架
            for si in range(shelf_width):
                for sj in range(shelf_length):
                    if i + si < height - 1 and j + sj < width - 2:
                        map_data[i + si][j + sj] = '#'

    # 创建拣选站（只在仓库右边界）
    picking_stations = []
    for i in range(3, height-2, 5):  # 减少间距，使拣选站更密集
        map_data[i][width-2] = 'P'
        picking_stations.append((i, width-2))

    # 收集所有货架坐标
    shelf_coords = []
    for i in range(height):
        for j in range(width):
            if map_data[i][j] == '#':
                shelf_coords.append((i, j))

    return map_data, picking_stations, shelf_coords


def bfs(map_data, start, end):
    queue = [start]
    visited = {start}
    directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]
    height, width = len(map_data), len(map_data[0])

    while queue:
        current = queue.pop(0)
        if current == end:
            return True
        for dx, dy in directions:
            new_x, new_y = current[0] + dx, current[1] + dy
            if 0 <= new_x < height and 0 <= new_y < width and map_data[new_x][new_y] in ['.', 'P'] and (new_x, new_y) not in visited:
                queue.append((new_x, new_y))
                visited.add((new_x, new_y))
    return False


def generate_order_tasks(shelf_locations, num_orders, min_items=1, max_items=5):
    """
    生成多个订单任务，每个订单只包含货架位置
    确保不同订单之间的货仓坐标不重复，避免多个机器人同时前往同一个货仓位置
    
    参数:
    - shelf_locations: 货架坐标列表
    - num_orders: 要生成的订单数量
    - min_items: 每个订单最少包含的货架数量
    - max_items: 每个订单最多包含的货架数量
    
    返回:
    - orders: 订单列表，每个订单是一个字典，包含货架坐标列表
    """
    if not shelf_locations or num_orders <= 0:
        return []
    
    orders = []
    used_shelf_positions = set()  # 跟踪已使用的货架位置
    
    # 检查是否有足够的货架位置来生成所有订单
    total_required_items = num_orders * min_items
    if total_required_items > len(shelf_locations):
        print(f"错误：需要至少 {total_required_items} 个货架位置来生成 {num_orders} 个订单（每个至少 {min_items} 个物品），但只有 {len(shelf_locations)} 个可用货架位置")
        return []
    
    # 检查每个订单所需的最大货架数量是否超过可用货架总数
    if max_items > len(shelf_locations):
        print(f"警告：每个订单所需的最大货架数量({max_items})超过了可用货架总数({len(shelf_locations)})")
        max_items = len(shelf_locations)
    
    # 生成订单
    for order_idx in range(num_orders):
        # 计算当前订单可用的货架位置
        available_shelves = [pos for pos in shelf_locations if pos not in used_shelf_positions]
        
        # 检查是否还有足够的货架位置
        if len(available_shelves) < min_items:
            print(f"警告：在生成第 {order_idx + 1} 个订单时，可用货架位置不足（需要至少 {min_items} 个，但只有 {len(available_shelves)} 个可用）")
            break
        
        # 为当前订单随机选择货架数量
        max_possible_items = min(max_items, len(available_shelves))
        num_items = random.randint(min_items, max_possible_items)
        
        # 随机选择不重复的货架位置（确保与之前所有订单都不重复）
        order_items = random.sample(available_shelves, num_items)
        
        # 将选中的货架位置标记为已使用
        used_shelf_positions.update(order_items)
        
        # 创建订单
        order = {
            "items": order_items
        }
        orders.append(order)
    
    # 验证所有货仓目标都不重复
    if not verify_no_duplicate_targets(orders):
        print(f"错误：发现重复的货仓目标")
        return []
    
    # 打印统计信息
    total_items_used = len(used_shelf_positions)
    total_shelves_available = len(shelf_locations)
    utilization_rate = (total_items_used / total_shelves_available) * 100 if total_shelves_available > 0 else 0
    
    print(f"订单生成完成:")
    print(f"  - 成功生成订单数: {len(orders)} / {num_orders}")
    print(f"  - 使用的货架位置数: {total_items_used} / {total_shelves_available}")
    print(f"  - 货架利用率: {utilization_rate:.1f}%")
    print(f"  - 验证：所有货仓目标都不重复 ✓")
    
    return orders


def save_map_file(map_data, picking_stations, orders, file_path, format="txt"):
    """
    保存地图文件，支持txt和json格式
    
    参数:
    - map_data: 地图数据
    - picking_stations: 拣选站坐标列表
    - orders: 订单列表
    - file_path: 文件路径
    - format: 文件格式，支持"txt"和"json"
    """
    if format.lower() == "json":
        save_map_json(map_data, picking_stations, orders, file_path)
    else:
        save_map_txt(map_data, picking_stations, orders, file_path)


def save_map_txt(map_data, picking_stations, orders, file_path):
    """以文本格式保存地图和订单信息"""
    with open(file_path, 'w') as f:
        # 写入地图尺寸
        f.write(f"{len(map_data)} {len(map_data[0])}\n")
        
        # 写入地图数据
        for row in map_data:
            f.write(' '.join(row) + '\n')
        
        # 写入拣选站数量和坐标
        f.write(f"{len(picking_stations)}\n")
        for station in picking_stations:
            f.write(f"{station[0]} {station[1]}\n")
        
        # 写入订单数量
        f.write(f"{len(orders)}\n")
        
        # 写入每个订单的信息（不包含拣选站信息）
        for order in orders:
            items = order["items"]
            
            # 写入订单中的货架数量
            f.write(f"{len(items)}\n")
            
            # 写入订单中的每个货架坐标
            for item in items:
                f.write(f"{item[0]} {item[1]}\n")


def verify_no_duplicate_targets(orders):
    """
    验证订单中所有货仓目标都不重复
    
    参数:
    - orders: 订单列表
    
    返回:
    - bool: True表示没有重复，False表示有重复
    """
    all_targets = set()
    for order in orders:
        for item in order["items"]:
            if item in all_targets:
                return False
            all_targets.add(item)
    return True


def save_map_json(map_data, picking_stations, orders, file_path):
    """以JSON格式保存地图和订单信息"""
    # 将地图数据转换为字符串列表，便于JSON序列化
    map_str = []
    for row in map_data:
        map_str.append(''.join(row))
    
    # 构建JSON数据结构
    data = {
        "map": {
            "height": len(map_data),
            "width": len(map_data[0]),
            "data": map_str
        },
        "picking_stations": [{"row": ps[0], "col": ps[1]} for ps in picking_stations],
        "orders": []
    }
    
    # 添加订单信息（不包含拣选站信息）
    for order in orders:
        items = order["items"]
        order_data = {
            "items": [{"row": item[0], "col": item[1]} for item in items]
        }
        data["orders"].append(order_data)
    
    # 写入JSON文件
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def generate_maps_folder(num_files, width, height, aisle_width=2, shelf_width=2, shelf_length=4, 
                         num_orders=20, min_items=1, max_items=5, folder_name='warehouse_maps', format="txt"):
    """
    生成多个仓库地图文件
    
    参数:
    - num_files: 生成的文件数量
    - width: 地图宽度
    - height: 地图高度
    - aisle_width: 通道宽度
    - shelf_width: 货架宽度
    - shelf_length: 货架长度
    - num_orders: 每个地图生成的订单数量
    - min_items: 每个订单最少包含的货架数量
    - max_items: 每个订单最多包含的货架数量
    - folder_name: 保存文件的文件夹名称
    - format: 文件格式，支持"txt"和"json"
    """
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
    
    for i in range(num_files):
        # 使用generate_warehouse_map函数生成地图和货架坐标
        map_data, picking_stations, shelf_coords = generate_warehouse_map(width, height, aisle_width, shelf_width, shelf_length)
        
        # 确保有足够的货架位置
        if not shelf_coords:
            print(f"警告：地图 {i} 没有足够的货架位置，跳过生成")
            continue
            
        if not picking_stations:
            print(f"警告：地图 {i} 没有拣选站，跳过生成")
            continue

        # 生成订单任务（不包含拣选站分配）
        orders = generate_order_tasks(shelf_coords, num_orders, min_items, max_items)
        
        # 验证订单生成是否成功
        if not orders:
            print(f"错误：地图 {i} 订单生成失败，跳过保存")
            continue
        
        # 最终验证：确保所有货仓目标都不重复
        if not verify_no_duplicate_targets(orders):
            print(f"错误：地图 {i} 存在重复货仓目标，跳过保存")
            continue
        
        # 根据格式确定文件扩展名
        extension = ".json" if format.lower() == "json" else ".txt"
        file_path = os.path.join(folder_name, f'warehouse_map_{i}{extension}')
        
        # 保存地图文件
        save_map_file(map_data, picking_stations, orders, file_path, format)
        
        # 统计信息
        num_shelves = len(shelf_coords)
        total_items = sum(len(order["items"]) for order in orders)
        avg_items = total_items / len(orders) if orders else 0
        
        print(f"仓库地图 {i} 已生成并保存为 {file_path}")
        print(f"  - 格式: {format}")
        print(f"  - 拣选站数量: {len(picking_stations)}")
        print(f"  - 货架数量: {num_shelves}")
        print(f"  - 订单数量: {len(orders)}")
        print(f"  - 订单总货架数量: {total_items}")
        print(f"  - 平均每个订单货架数量: {avg_items:.2f}")
    
    print(f"\n所有地图生成完成！")
    print(f"✓ 所有货仓目标都不重复")
    print(f"✓ 共生成 {num_files} 个有效地图文件")


if __name__ == "__main__":
    num_files = 10
    width = 20  # 地图宽度
    height = 30  # 地图高度
    aisle_width = 1   # 通道宽度
    shelf_width = 2   # 货架宽度
    shelf_length = 5  # 货架长度
    
    # 设置订单参数
    min_items = 6     # 每个订单最少包含的货架数量
    max_items = 6     # 每个订单最多包含的货架数量
    num_orders = 20  # 直接设置订单数量
    
    print(f"地图参数:")
    print(f"  - 地图尺寸: {width} x {height}")
    print(f"  - 订单数量: {num_orders}")
    print(f"  - 每个订单物品数: {min_items}-{max_items}")
    
    format = "json"   # 文件格式，支持"txt"和"json"
    
    generate_maps_folder(num_files, width, height, aisle_width, shelf_width, shelf_length, 
                         num_orders, min_items, max_items, format=format)