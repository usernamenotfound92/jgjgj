"""
PCB 元件布局优化 — 通用框架 (framework.py)

本文件提供统一的：
1. 数据结构与解析（.nodes / .nets / .pl）
2. HPWL 计算与约束检查
3. 优化器抽象基类

所有具体优化算法应继承 Optimizer 基类，并实现 optimize 方法。
"""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# ============================================================================
# 1. 基础数据结构
# ============================================================================

@dataclass
class Point:
    """二维坐标点"""
    x: float
    y: float


@dataclass
class Component:
    """PCB 元件"""
    name: str
    width: float
    height: float
    x: float = 0.0
    y: float = 0.0
    orientation: str = 'N'
    initial_orientation: str = 'N'

    @staticmethod
    def _orientation_index(orientation: str) -> int:
        return {'N': 0, 'E': 1, 'S': 2, 'W': 3}.get(orientation, 0)

    @property
    def orientation_delta(self) -> int:
        """当前朝向相对初始朝向的旋转步数，每步为顺时针 90 度。"""
        current = self._orientation_index(self.orientation)
        initial = self._orientation_index(self.initial_orientation)
        return (current - initial) % 4

    @property
    def physical_width(self) -> float:
        """考虑相对初始朝向旋转后的实际物理宽度。"""
        if self.orientation_delta in (1, 3):
            return self.height
        return self.width

    @property
    def physical_height(self) -> float:
        """考虑相对初始朝向旋转后的实际物理高度。"""
        if self.orientation_delta in (1, 3):
            return self.width
        return self.height

    @property
    def center(self) -> Point:
        """元件中心坐标"""
        return Point(self.x + self.physical_width / 2.0, self.y + self.physical_height / 2.0)

    @property
    def left(self) -> float:
        return self.x

    @property
    def right(self) -> float:
        return self.x + self.physical_width

    @property
    def bottom(self) -> float:
        return self.y

    @property
    def top(self) -> float:
        return self.y + self.physical_height


@dataclass
class Pin:
    """引脚：记录所属元件及相对元件中心的偏移量"""
    component_name: str
    dx: float
    dy: float


@dataclass
class Net:
    """网络：一组相互连接的引脚"""
    name: str
    pins: List[Pin] = field(default_factory=list)


# ============================================================================
# 2. PCB 布局管理类
# ============================================================================

class PCBLayout:
    """
    管理整个 PCB 布局，包含：
    - 元件列表
    - 网络列表
    - 画布边界
    - HPWL 计算、合法性检查、文件读写
    """

    def __init__(self):
        self.components: Dict[str, Component] = {}
        self.nets: List[Net] = []
        # 画布边界，将在读取 .pl 文件时自动计算并扩展
        self.canvas_left: float = 0.0
        self.canvas_right: float = 0.0
        self.canvas_bottom: float = 0.0
        self.canvas_top: float = 0.0

    # ---------------------------------------------------------------------
    # 2.1 文件解析
    # ---------------------------------------------------------------------

    def load_bookshelf(self, prefix: str) -> None:
        """
        根据前缀加载 Bookshelf 格式的三个文件：
        - {prefix}.nodes
        - {prefix}.nets
        - {prefix}.pl
        """
        base = prefix.removesuffix('.nodes').removesuffix('.nets').removesuffix('.pl')
        self._parse_nodes(base + '.nodes')
        self._parse_pl(base + '.pl')      # 先读 .pl 获取初始 orientation
        self._parse_nets(base + '.nets')  # 偏移量以初始 orientation 为参照存储
        self._update_canvas_bounds()

    def _parse_nodes(self, filepath: str) -> None:
        """解析 .nodes 文件"""
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#') or line.startswith('UCLA'):
                    continue
                if line.startswith('NumNodes') or line.startswith('NumTerminals'):
                    continue
                parts = line.split()
                if len(parts) >= 3:
                    name = parts[0]
                    width = float(parts[1])
                    height = float(parts[2])
                    self.components[name] = Component(name, width, height)

    def _parse_nets(self, filepath: str) -> None:
        """解析 .nets 文件"""
        current_net: Net | None = None
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#') or line.startswith('UCLA'):
                    continue
                if line.startswith('NumNets') or line.startswith('NumPins'):
                    continue

                if line.startswith('NetDegree'):
                    # 格式: NetDegree : 2 NET_NAME
                    match = re.search(r'NetDegree\s*:\s*\d+\s+(\S+)', line)
                    if match:
                        net_name = match.group(1)
                        current_net = Net(name=net_name)
                        self.nets.append(current_net)
                else:
                    # 格式: <component_name> I : dx dy
                    if current_net is not None:
                        parts = line.split(':')
                        if len(parts) == 2:
                            comp_part = parts[0].strip().split()
                            if len(comp_part) >= 1:
                                comp_name = comp_part[0]
                                offsets = parts[1].strip().split()
                                if len(offsets) >= 2:
                                    dx = float(offsets[0])
                                    dy = float(offsets[1])

                                    current_net.pins.append(
                                        Pin(component_name=comp_name, dx=dx, dy=dy)
                                    )

    def _parse_pl(self, filepath: str) -> None:
        """解析 .pl 文件"""
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#') or line.startswith('UCLA'):
                    continue
                parts = line.split(':')
                if len(parts) != 2:
                    continue
                left_parts = parts[0].strip().split()
                if len(left_parts) < 3:
                    continue
                name = left_parts[0]
                x = float(left_parts[1])
                y = float(left_parts[2])
                orientation = parts[1].strip().split()[0] if parts[1].strip() else 'N'
                initial_orientation = orientation
                match = re.search(r'initial_orientation\s+([NESW])', line)
                if match:
                    initial_orientation = match.group(1)

                if name in self.components:
                    comp = self.components[name]
                    comp.x = x
                    comp.y = y
                    comp.orientation = orientation
                    comp.initial_orientation = initial_orientation

    # ---------------------------------------------------------------------
    # 2.2 文件输出
    # ---------------------------------------------------------------------

    def save_pl(self, filepath: str) -> None:
        """
        输出 .pl 文件，格式与输入一致：
        <名称> <x> <y> : <朝向>
        """
        with open(filepath, 'w') as f:
            f.write('UCLA pl 1.0\n\n')
            for name in sorted(self.components.keys()):
                comp = self.components[name]
                f.write(
                    f'{comp.name} {comp.x:.0f} {comp.y:.0f} : {comp.orientation} '
                    f'# initial_orientation {comp.initial_orientation}\n'
                )

    # ---------------------------------------------------------------------
    # 2.3 HPWL 计算
    # ---------------------------------------------------------------------

    def get_pin_absolute_position(self, pin: Pin) -> Point | None:
        """计算引脚的绝对坐标（考虑元件朝向对引脚偏移的旋转）"""
        comp = self.components.get(pin.component_name)
        if comp is None:
            return None
        # 数据集中存储的是初始朝向下的偏移；若优化器改变朝向，
        # 只应用“当前朝向相对初始朝向”的旋转。
        dx, dy = pin.dx, pin.dy
        delta = comp.orientation_delta
        if delta == 1:
            dx, dy = dy, -dx
        elif delta == 2:
            dx, dy = -dx, -dy
        elif delta == 3:
            dx, dy = -dy, dx
        px = comp.x + comp.physical_width / 2.0 + dx
        py = comp.y + comp.physical_height / 2.0 + dy
        return Point(px, py)

    def compute_net_hpwl(self, net: Net) -> float:
        """计算单个网络的 HPWL 贡献"""
        xs: List[float] = []
        ys: List[float] = []
        for pin in net.pins:
            pos = self.get_pin_absolute_position(pin)
            if pos is not None:
                xs.append(pos.x)
                ys.append(pos.y)
        if len(xs) < 2:
            return 0.0
        return (max(xs) - min(xs)) + (max(ys) - min(ys))

    def compute_total_hpwl(self) -> float:
        """计算总 HPWL"""
        total = 0.0
        for net in self.nets:
            total += self.compute_net_hpwl(net)
        return total

    # ---------------------------------------------------------------------
    # 2.4 约束检查
    # ---------------------------------------------------------------------

    MIN_GAP: float = 2.0

    @staticmethod
    def _compute_gap(a_min: float, a_max: float, b_min: float, b_max: float) -> float:
        """
        计算一维方向上的 gap：
        gap = max(a_min, b_min) - min(a_max, b_max)
        gap > 0  表示分离
        gap <= 0 表示重叠或接触
        """
        return max(a_min, b_min) - min(a_max, b_max)

    def check_component_overlap(self, comp_a: Component, comp_b: Component) -> bool:
        """
        检查两个元件是否满足最小间距要求。
        合法当且仅当 gap_x >= MIN_GAP 或 gap_y >= MIN_GAP。
        返回 True 表示两元件间距合法（不重叠且不 violating）。
        """
        gap_x = self._compute_gap(comp_a.left, comp_a.right, comp_b.left, comp_b.right)
        gap_y = self._compute_gap(comp_a.bottom, comp_a.top, comp_b.bottom, comp_b.top)
        return (gap_x >= self.MIN_GAP) or (gap_y >= self.MIN_GAP)

    def is_valid_placement(self) -> bool:
        """
        检查当前布局是否满足所有硬约束：
        1. 任意两两元件间距 >= MIN_GAP（至少在 x 或 y 一个方向）
        2. 所有元件在画布边界内
        """
        comps = list(self.components.values())
        n = len(comps)
        for i in range(n):
            for j in range(i + 1, n):
                if not self.check_component_overlap(comps[i], comps[j]):
                    return False
        for comp in comps:
            if comp.left < self.canvas_left or comp.right > self.canvas_right:
                return False
            if comp.bottom < self.canvas_bottom or comp.top > self.canvas_top:
                return False
        return True

    def get_violations(self) -> List[str]:
        """
        返回所有约束违规的描述字符串列表（用于调试）。
        """
        violations: List[str] = []
        comps = list(self.components.values())
        n = len(comps)
        for i in range(n):
            for j in range(i + 1, n):
                if not self.check_component_overlap(comps[i], comps[j]):
                    violations.append(
                        f'Overlap/Gap violation: {comps[i].name} vs {comps[j].name}'
                    )
        for comp in comps:
            if comp.left < self.canvas_left:
                violations.append(f'Left overflow: {comp.name}')
            if comp.right > self.canvas_right:
                violations.append(f'Right overflow: {comp.name}')
            if comp.bottom < self.canvas_bottom:
                violations.append(f'Bottom overflow: {comp.name}')
            if comp.top > self.canvas_top:
                violations.append(f'Top overflow: {comp.name}')
        return violations

    # ---------------------------------------------------------------------
    # 2.5 画布边界管理
    # ---------------------------------------------------------------------

    def _update_canvas_bounds(self) -> None:
        """根据当前元件位置自动更新画布边界（取最大外接矩形）"""
        if not self.components:
            return
        comps = list(self.components.values())
        self.canvas_left = min(c.left for c in comps)
        self.canvas_right = max(c.right for c in comps)
        self.canvas_bottom = min(c.bottom for c in comps)
        self.canvas_top = max(c.top for c in comps)

    def set_canvas_bounds(
        self,
        left: float,
        right: float,
        bottom: float,
        top: float,
    ) -> None:
        """手动设置画布边界"""
        self.canvas_left = left
        self.canvas_right = right
        self.canvas_bottom = bottom
        self.canvas_top = top

    # ---------------------------------------------------------------------
    # 2.6 辅助工具
    # ---------------------------------------------------------------------

    def clone(self) -> PCBLayout:
        """深拷贝当前布局，用于算法中保留历史最优解"""
        new_layout = PCBLayout()
        new_layout.canvas_left = self.canvas_left
        new_layout.canvas_right = self.canvas_right
        new_layout.canvas_bottom = self.canvas_bottom
        new_layout.canvas_top = self.canvas_top

        for name, comp in self.components.items():
            new_layout.components[name] = Component(
                name=comp.name,
                width=comp.width,
                height=comp.height,
                x=comp.x,
                y=comp.y,
                orientation=comp.orientation,
                initial_orientation=comp.initial_orientation,
            )

        for net in self.nets:
            new_pins = [
                Pin(p.component_name, p.dx, p.dy) for p in net.pins
            ]
            new_layout.nets.append(Net(net.name, new_pins))

        return new_layout

    def get_component_positions(self) -> Dict[str, Tuple[float, float]]:
        """获取当前所有元件的位置字典"""
        return {name: (comp.x, comp.y) for name, comp in self.components.items()}

    def set_component_position(self, name: str, x: float, y: float) -> None:
        """设置单个元件的位置"""
        if name in self.components:
            self.components[name].x = x
            self.components[name].y = y

    def set_positions_from_dict(self, positions: Dict[str, Tuple[float, float]]) -> None:
        """从字典批量设置元件位置"""
        for name, (x, y) in positions.items():
            self.set_component_position(name, x, y)

    def __repr__(self) -> str:
        return (
            f'<PCBLayout comps={len(self.components)} nets={len(self.nets)} '
            f'hpwl={self.compute_total_hpwl():.2f} valid={self.is_valid_placement()}>'
        )


# ============================================================================
# 3. 优化器抽象基类
# ============================================================================

class Optimizer(ABC):
    """
    所有布局优化算法的抽象基类。

    子类必须实现：
    - optimize(layout: PCBLayout) -> PCBLayout

    可选重写：
    - on_iteration_end(iteration: int, hpwl: float): 每轮迭代结束后的回调（如打印日志、记录曲线）
    """

    def __init__(self, max_iterations: int = 1000, verbose: bool = True):
        self.max_iterations = max_iterations
        self.verbose = verbose
        self.history: List[Tuple[int, float]] = []

    @abstractmethod
    def optimize(self, layout: PCBLayout) -> PCBLayout:
        """
        对给定布局执行优化，返回优化后的新布局。
        注意：不应修改输入 layout，建议返回 layout.clone() 或新的布局对象。
        """
        raise NotImplementedError

    def on_iteration_end(self, iteration: int, hpwl: float) -> None:
        """每轮迭代结束后的回调，用于记录收敛曲线等"""
        self.history.append((iteration, hpwl))
        if self.verbose and iteration % max(1, self.max_iterations // 10) == 0:
            print(f'[Iter {iteration:>5}] HPWL = {hpwl:.2f}')

    def get_history(self) -> List[Tuple[int, float]]:
        """获取优化过程中的 (iteration, hpwl) 历史记录"""
        return self.history

    def run(self, layout: PCBLayout) -> PCBLayout:
        """
        便捷方法：直接运行优化并打印前后对比。
        """
        print(f'Initial HPWL: {layout.compute_total_hpwl():.2f}')
        print(f'Initial Valid: {layout.is_valid_placement()}')
        result = self.optimize(layout)
        print(f'Final   HPWL: {result.compute_total_hpwl():.2f}')
        print(f'Final   Valid: {result.is_valid_placement()}')
        return result


# ============================================================================
# 4. 便捷入口
# ============================================================================

def load_dataset(dataset_dir: str) -> PCBLayout:
    """
    从目录中自动寻找前缀并加载数据集。
    例如：load_dataset('data/small-5_original_artifacts')
    """
    # 尝试自动匹配目录下的 .nodes 文件前缀
    nodes_files = [f for f in os.listdir(dataset_dir) if f.endswith('.nodes')]
    if not nodes_files:
        raise FileNotFoundError(f'在 {dataset_dir} 中未找到 .nodes 文件')
    prefix = os.path.join(dataset_dir, nodes_files[0].replace('.nodes', ''))
    layout = PCBLayout()
    layout.load_bookshelf(prefix)
    return layout


# ============================================================================
# 使用示例（可作为参考，不实际运行）
# ============================================================================
if __name__ == '__main__':
    # 示例：加载数据并计算初始 HPWL
    # layout = load_dataset('data/small-5_original_artifacts')
    # print(layout)
    pass
