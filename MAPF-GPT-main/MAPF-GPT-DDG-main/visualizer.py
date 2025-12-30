import matplotlib.pyplot as plt
import numpy as np
from map_loader import WarehouseMap
import matplotlib as mpl
from matplotlib.colors import ListedColormap
import os

# 设置中文字体
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if os.path.exists(FONT_PATH):
    mpl.font_manager.fontManager.addfont(FONT_PATH)
    _font_prop = mpl.font_manager.FontProperties(fname=FONT_PATH)
    plt.rcParams['font.family'] = _font_prop.get_name()
else:
    print(f"未找到字体文件: {FONT_PATH}，将使用默认字体。")
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

class MapVisualizer:
    def __init__(self, warehouse_map: WarehouseMap, enable_display: bool = False, robots: list = None):
        print("初始化地图可视化器...")
        self.warehouse_map = warehouse_map
        self.height = warehouse_map.height
        self.width = warehouse_map.width
        self.enable_display = enable_display
        self.robots = robots or []
        self.fig = None
        self.ax = None
        self._plot_initialized = False
        self.map_matrix = self._create_map_matrix()
        self.map_cmap = ListedColormap(['white', 'black', 'gray'])
        self.picking_station_markers = []
        self.robot_markers = []
        self.target_markers = []
        self.time_step_text = None
        if not self.enable_display:
            print("当前为非展示模式，使用 -s / --show 开启可视化。")

    def _ensure_plot(self):
        """惰性初始化绘图窗口"""
        if self._plot_initialized:
            return
        self.fig, self.ax = plt.subplots(figsize=(15, 15))
        print(f"创建图形窗口: {self.fig}")
        self.ax.imshow(self.map_matrix, cmap=self.map_cmap)
        self._add_warehouse_grid()
        self._add_picking_stations()
        self._add_robots()
        self._add_robot_positions()  # 添加机器人初始位置
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self._add_legend()
        self._plot_initialized = True
    
    def _add_robot_positions(self):
        """添加机器人初始位置标记"""
        if self.ax is None or not self.robots:
            return
        
        # 定义机器人颜色
        robot_colors = ['blue', 'green', 'orange', 'purple', 'brown', 'pink', 'cyan', 'magenta']
        
        for robot in self.robots:
            robot_id = robot['id']
            start_pos = robot['start_pos']
            color = robot_colors[robot_id % len(robot_colors)]
            
            # 机器人当前位置标记 - 圆形
            robot_circle = plt.Circle((start_pos[1], start_pos[0]), 0.3, 
                                    facecolor=color, edgecolor='black', linewidth=2)
            self.ax.add_patch(robot_circle)
            self.robot_markers.append(robot_circle)
            
            # 添加机器人ID标签
            text = self.ax.text(start_pos[1], start_pos[0], str(robot_id), 
                        ha='center', va='center', fontsize=10, fontweight='bold', color='white')
            self.robot_markers.append(text)

    def update_time_step(self, time_step: int):
        """更新左上角的时间步显示"""
        if not self.enable_display:
            return
        self._ensure_plot()
        label = f"时间步: {time_step}"
        if self.time_step_text is None:
            self.time_step_text = self.ax.text(
                0.01, 0.99, label,
                transform=self.ax.transAxes,
                ha='left', va='top',
                fontsize=14, fontweight='bold',
                color='black', bbox=dict(facecolor='white', alpha=0.6, edgecolor='none')
            )
        else:
            self.time_step_text.set_text(label)
        self.fig.canvas.draw_idle()
        
    def _add_warehouse_grid(self):
        """为货仓区域和墙体添加网格线"""
        if self.ax is None:
            return
        warehouse_positions = []
        for i in range(self.height):
            for j in range(self.width):
                if self.warehouse_map.grid[i][j] == '#':
                    warehouse_positions.append((i, j))
        for i, j in warehouse_positions:
            self.ax.plot([j-0.5, j+0.5], [i-0.5, i-0.5], 'k-', linewidth=1)
            self.ax.plot([j-0.5, j+0.5], [i+0.5, i+0.5], 'k-', linewidth=1)
            self.ax.plot([j-0.5, j-0.5], [i-0.5, i+0.5], 'k-', linewidth=1)
            self.ax.plot([j+0.5, j+0.5], [i-0.5, i+0.5], 'k-', linewidth=1)
        
        # 只在墙体外侧画黑线
        for i in range(self.height):
            for j in range(self.width):
                if self.warehouse_map.grid[i][j] == '@':
                    # 上边
                    if i == 0 or self.warehouse_map.grid[i-1][j] != '@':
                        self.ax.plot([j-0.5, j+0.5], [i-0.5, i-0.5], color='black', linewidth=1)
                    # 下边
                    if i == self.height-1 or self.warehouse_map.grid[i+1][j] != '@':
                        self.ax.plot([j-0.5, j+0.5], [i+0.5, i+0.5], color='black', linewidth=1)
                    # 左边
                    if j == 0 or self.warehouse_map.grid[i][j-1] != '@':
                        self.ax.plot([j-0.5, j-0.5], [i-0.5, i+0.5], color='black', linewidth=1)
                    # 右边
                    if j == self.width-1 or self.warehouse_map.grid[i][j+1] != '@':
                        self.ax.plot([j+0.5, j+0.5], [i-0.5, i+0.5], color='black', linewidth=1)
    
    def _add_picking_stations(self):
        """添加拣选站标记"""
        if self.ax is None:
            return
        for i in range(self.height):
            for j in range(self.width):
                if self.warehouse_map.grid[i][j] == 'P':
                    # 拣选站标记 - 使用2*2的方形标记，红色
                    rect = plt.Rectangle((j-1.5, i-1), 2.0, 2.0, 
                                       facecolor='red', edgecolor='none')
                    self.ax.add_patch(rect)
                    self.picking_station_markers.append(rect)
    
    def _add_robots(self):
        """不在初始化时添加目标标记，将在update_robots中动态更新"""
        pass
    
    def _add_legend(self):
        """添加图例"""
        if self.ax is None:
            return
        # 创建图例元素
        legend_elements = []
        legend_labels = []
        
        # 货仓标记
        legend_shelf, = plt.plot([], [], 's', color='gray', markersize=8, label='货仓')
        legend_elements.append(legend_shelf)
        legend_labels.append('货仓')
        
        # 拣选站标记
        if self.picking_station_markers:
            legend_station, = plt.plot([], [], 's', color='red', markersize=15, label='拣选站')
            legend_elements.append(legend_station)
            legend_labels.append('拣选站')
        
        # 目标货舱标记
        if self.robots:
            legend_target, = plt.plot([], [], '*', color='blue', markersize=15, label='目标货舱')
            legend_elements.append(legend_target)
            legend_labels.append('目标货舱')
        
        # 显示图例
        ncol = min(len(legend_elements), 4)  # 最多4列
        self.ax.legend(legend_elements, legend_labels, 
                          loc='upper center', bbox_to_anchor=(0.5, -0.02), 
                      fontsize=12, ncol=ncol, frameon=False)
        
    def _create_map_matrix(self) -> np.ndarray:
        """创建地图矩阵"""
        print("创建地图矩阵...")
        map_matrix = np.zeros((self.height, self.width))
        for i in range(self.height):
            for j in range(self.width):
                cell = self.warehouse_map.grid[i][j]
                if cell == '@':  # 墙
                    map_matrix[i, j] = 0  # 墙体格子和通道一样为白色
                elif cell == '#':  # 货架
                    map_matrix[i, j] = 1
                else:  # 空闲区域
                    map_matrix[i, j] = 0
        return map_matrix
    
    def update_robots(self, current_positions, step_delay=0.01):
        """
        更新机器人位置并刷新显示
        
        参数:
        - current_positions: 当前机器人位置列表 [(row, col), ...]
        - step_delay: 每步之间的延迟时间（秒），默认0.01秒
        """
        if not self.enable_display:
            return
        
        self._ensure_plot()
        
        # 移除旧的机器人标记和目标标记
        for marker in self.robot_markers:
            marker.remove()
        self.robot_markers.clear()
        
        for marker in self.target_markers:
            marker.remove()
        self.target_markers.clear()
        
        # 定义机器人颜色
        robot_colors = ['blue', 'green', 'orange', 'purple', 'brown', 'pink', 'cyan', 'magenta']
        
        # 绘制新的机器人位置和当前货舱目标
        for idx, pos in enumerate(current_positions):
            if idx < len(self.robots):
                robot_id = self.robots[idx]['id']
                robot = self.robots[idx]
                color = robot_colors[robot_id % len(robot_colors)]
                
                # 机器人当前位置标记 - 圆形
                robot_circle = plt.Circle((pos[1], pos[0]), 0.3, 
                                        facecolor=color, edgecolor='black', linewidth=2)
                self.ax.add_patch(robot_circle)
                self.robot_markers.append(robot_circle)
                
                # 添加机器人ID标签
                text = self.ax.text(pos[1], pos[0], str(robot_id), 
                            ha='center', va='center', fontsize=10, fontweight='bold', color='white')
                self.robot_markers.append(text)
                
                # 绘制目标货舱（在取货、送货、归还阶段始终显示）
                # 只要机器人有分配的订单且正在处理任务，就显示当前货舱位置
                if 'assigned_order' in robot and robot['assigned_order'] is not None:
                    state = robot.get('state')
                    if state is not None:
                        state_value = state.value if hasattr(state, 'value') else str(state)
                        # 只要不是 IDLE 或 COMPLETED，就显示当前货舱目标
                        if state_value not in ['idle', 'completed']:
                            # 获取当前处理的货舱位置
                            items = robot['assigned_order'].get('items', [])
                            current_item_idx = robot.get('current_item_index', 0)
                            if current_item_idx < len(items):
                                shelf_item = items[current_item_idx]
                                shelf_pos = (shelf_item['row'], shelf_item['col'])
                                
                                # 货舱目标标记 - 星形
                                target_star = plt.scatter(shelf_pos[1], shelf_pos[0], s=200, marker='*', 
                                                        c=color, edgecolors='black', linewidth=2, zorder=10)
                                self.target_markers.append(target_star)
                                
                                # 添加目标货舱标签
                                target_text = self.ax.text(shelf_pos[1] + 0.4, shelf_pos[0], f'货舱{robot_id}', 
                                            ha='left', va='center', fontsize=8, fontweight='bold', color=color)
                                self.target_markers.append(target_text)
        
        # 刷新显示
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(step_delay)
    
    def show(self):
        """显示地图"""
        if not self.enable_display:
            print("未开启展示模式，跳过显示窗口。")
            return

        self._ensure_plot()
        plt.ion()
        try:
            plt.show(block=False)
            while plt.fignum_exists(self.fig.number):
                plt.pause(0.1)
        finally:
            if self.fig is not None and plt.fignum_exists(self.fig.number):
                plt.close(self.fig)
            plt.ioff()