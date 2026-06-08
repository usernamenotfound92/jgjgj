# PCB 元件布局优化

本项目用于读取 Bookshelf 格式的 PCB 布局数据，优化元件位置以降低 HPWL，并输出优化后的 `.pl` 文件。

## 环境

```bash
python3 -m pip install -r requirements.txt
```

优化程序本身只使用 Python 标准库；`matplotlib` 仅用于生成可视化图片。

## 批量优化

默认优化 `small-1` 到 `small-4`：

```bash
python3 optimize_pcb.py --output-root outputs --iterations 1000 --quiet
```

输出内容：

- `outputs/small-N_optimized/small-N_optimized.pl`
- `outputs/small-N_optimized/small-N_optimized.nodes`
- `outputs/small-N_optimized/small-N_optimized.nets`
- `outputs/summary.csv`

也可以只优化单个数据集：

```bash
python3 optimize_pcb.py data/small-1_original_artifacts --output-root outputs --iterations 1500 --seed 7
```

## 可视化

```bash
python3 visualize_pcb.py data/small-1_original_artifacts -o results/small-1_original.png
python3 visualize_pcb.py outputs/small-1_optimized -o outputs/small-1_optimized_visualization.png
```

## 核心文件

- `framework.py`: 数据结构、Bookshelf 解析、HPWL 计算、约束检查、优化器抽象基类。
- `optimize_pcb.py`: 贪心合法化 + 平移/旋转局部搜索 + 成对交换 refinement，以及批量运行入口。
- `visualize_pcb.py`: 布局、引脚和网络可视化工具。
- `report.md`: 实验方法、参数和结果汇总。
