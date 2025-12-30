import argparse
from typing import List, Tuple

from map_loader import WarehouseMap


def build_accessibility_grid(warehouse: WarehouseMap) -> List[List[bool]]:
    """返回每个坐标是否可通行的布尔矩阵"""
    grid = []
    for r in range(warehouse.height):
        row = []
        for c in range(warehouse.width):
            row.append(warehouse.is_valid_position((r, c)))
        grid.append(row)
    return grid


def print_grid(title: str, rows: List[str]) -> None:
    print(f"\n== {title} ==")
    for line in rows:
        print(line)


def render_original_map(warehouse: WarehouseMap) -> List[str]:
    return [''.join(row) for row in warehouse.grid]


def render_accessibility_map(access_grid: List[List[bool]]) -> List[str]:
    """用 ASCII 可视化可行性: 'O' 表示可通行, 'X' 表示不可通行"""
    rows = []
    for bool_row in access_grid:
        row_chars = ['O' if cell else 'X' for cell in bool_row]
        rows.append(''.join(row_chars))
    return rows


def list_blocked_cells(warehouse: WarehouseMap, access_grid: List[List[bool]]) -> List[Tuple[int, int, str]]:
    blocked = []
    for r in range(warehouse.height):
        for c in range(warehouse.width):
            if not access_grid[r][c]:
                blocked.append((r, c, warehouse.grid[r][c]))
    return blocked


def main():
    parser = argparse.ArgumentParser(
        description="打印指定仓库地图中每个坐标是否可通行，并生成可视化图"
    )
    parser.add_argument("map_file", help="地图文件路径（json 或 txt）")
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="列出前 K 个不可通行坐标供排查，默认 20"
    )
    args = parser.parse_args()

    warehouse = WarehouseMap(args.map_file)
    access_grid = build_accessibility_grid(warehouse)

    print_grid("原始地图", render_original_map(warehouse))
    print_grid("可通行性 (O=可走, X=受限)", render_accessibility_map(access_grid))

    blocked_cells = list_blocked_cells(warehouse, access_grid)
    print(f"\n总不可通行坐标: {len(blocked_cells)}")
    if blocked_cells:
        print(f"展示前 {min(args.top_k, len(blocked_cells))} 个：")
        for row, col, symbol in blocked_cells[:args.top_k]:
            print(f"  ({row}, {col}) -> '{symbol}' 阻挡")


if __name__ == "__main__":
    main()

