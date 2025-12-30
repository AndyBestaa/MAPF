import json
import os
import random
from typing import Dict, List, Tuple

class WarehouseMap:
    def __init__(self, map_file: str):
        self.map_data = self.load_map_data(map_file)
        self.height = self.map_data["map"]["height"]
        self.width = self.map_data["map"]["width"]
        self.grid = [list(row) for row in self.map_data["map"]["data"]]
        self.picking_stations = self.map_data["picking_stations"]
        
    def load_map_data(self, file_path: str) -> Dict:
        """加载地图数据，支持 json 与 txt"""
        _, ext = os.path.splitext(file_path)
        ext = ext.lower()
        if ext == '.json':
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        if ext == '.txt':
            return self._load_from_txt(file_path)
        raise ValueError(f"不支持的地图文件格式: {ext}")

    def _load_from_txt(self, file_path: str) -> Dict:
        """解析 txt 格式地图并转换为通用结构"""
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip()]

        if not lines:
            raise ValueError(f"地图文件为空: {file_path}")

        height, width = map(int, lines[0].split())
        cursor = 1
        grid_rows = []
        for _ in range(height):
            row_tokens = lines[cursor].split()
            if len(row_tokens) != width:
                raise ValueError("地图行列与声明尺寸不一致")
            grid_rows.append(''.join(row_tokens))
            cursor += 1

        num_stations = int(lines[cursor])
        cursor += 1
        picking_stations = []
        for _ in range(num_stations):
            row, col = map(int, lines[cursor].split())
            picking_stations.append({"row": row, "col": col})
            cursor += 1

        num_orders = int(lines[cursor])
        cursor += 1
        orders = []
        for _ in range(num_orders):
            num_items = int(lines[cursor])
            cursor += 1
            items = []
            for _ in range(num_items):
                row, col = map(int, lines[cursor].split())
                items.append({"row": row, "col": col})
                cursor += 1
            orders.append({"items": items})

        return {
            "map": {
                "height": height,
                "width": width,
                "data": grid_rows,
            },
            "picking_stations": picking_stations,
            "orders": orders,
        }
    
    def is_valid_position(self, position: Tuple[int, int]) -> bool:
        """检查位置是否有效(不是墙)"""
        row, col = position
        if not (0 <= row < self.height and 0 <= col < self.width):
            return False
        
        # 检查是否是墙（拣选站允许通行）
        if self.grid[row][col] == '@':
            return False
            
        return True
    
    def is_channel_position(self, position: Tuple[int, int]) -> bool:
        """检查位置是否是通道"""
        row, col = position
        if not (0 <= row < self.height and 0 <= col < self.width):
            return False
        
        # 只有通道位置才有效
        return self.grid[row][col] == '.'
    
    def get_picking_station_cols(self) -> set:
        """获取所有拣选站的列坐标"""
        return {station["col"] for station in self.picking_stations}
    
    def get_valid_positions(self) -> List[Tuple[int, int]]:
        """获取所有有效位置"""
        valid_positions = []
        for row in range(self.height):
            for col in range(self.width):
                if self.is_valid_position((row, col)):
                    valid_positions.append((row, col))
        return valid_positions
    
    def get_channel_positions(self) -> List[Tuple[int, int]]:
        """获取所有通道位置"""
        channel_positions = []
        for row in range(self.height):
            for col in range(self.width):
                if self.is_channel_position((row, col)):
                    channel_positions.append((row, col))
        return channel_positions
    
    def print_map(self, robot_positions: List[Tuple[int, int]] = None):
        """打印地图和机器人位置"""
        # 创建地图副本
        display_map = [list(row) for row in self.grid]
        
        # 在地图上标记机器人位置
        if robot_positions:
            for pos in robot_positions:
                row, col = pos
                display_map[row][col] = 'R'
        
        # 打印地图
        print("\n当前地图状态:")
        for row in display_map:
            print(''.join(row))
        print("\n图例:")
        print("@ - 墙")
        print("# - 货架")
        print("P - 拣选站")
        print("R - 机器人")
        print("  - 通道")
    
    def generate_robots(self, num_robots: int = 5) -> List[Dict]:
        """
        随机生成机器人起点和目标点
        
        参数:
        - num_robots: 机器人数量
        
        返回:
        - robots: 机器人列表，每个包含 start_pos 和 target_pos
        """
        # 只允许可通行的空地位置，避免生成在货架或拣选站上
        valid_positions = []
        for row in range(self.height):
            for col in range(self.width):
                cell = self.grid[row][col]
                if cell not in ('@', '#', 'P'):  # 排除墙、货架、拣选站
                    valid_positions.append((row, col))
        
        if len(valid_positions) < num_robots * 2:
            raise ValueError(f"可用位置不足：需要 {num_robots * 2} 个位置，但只有 {len(valid_positions)} 个")
        
        # 随机选择不重复的位置
        selected_positions = random.sample(valid_positions, num_robots * 2)
        
        robots = []
        for i in range(num_robots):
            start_pos = selected_positions[i * 2]
            target_pos = selected_positions[i * 2 + 1]
            robots.append({
                "id": i,
                "start_pos": start_pos,
                "target_pos": target_pos
            })
        
        return robots
    
    def generate_robots_start_only(self, num_robots: int = 5) -> List[Dict]:
        """
        随机生成机器人起点（不生成目标点）
        
        参数:
        - num_robots: 机器人数量
        
        返回:
        - robots: 机器人列表，每个只包含 start_pos
        """
        # 只允许可通行的空地位置，避免生成在货架或拣选站上
        valid_positions = []
        for row in range(self.height):
            for col in range(self.width):
                cell = self.grid[row][col]
                if cell not in ('@', '#', 'P'):  # 排除墙、货架、拣选站
                    valid_positions.append((row, col))
        
        if len(valid_positions) < num_robots:
            raise ValueError(f"可用位置不足：需要 {num_robots} 个位置，但只有 {len(valid_positions)} 个")
        
        # 随机选择不重复的位置
        selected_positions = random.sample(valid_positions, num_robots)
        
        robots = []
        for i in range(num_robots):
            start_pos = selected_positions[i]
            robots.append({
                "id": i,
                "start_pos": start_pos
            })
        
        return robots 