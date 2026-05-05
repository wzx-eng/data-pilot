"""数据可视化模块"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from pathlib import Path

matplotlib.use('Agg')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class Visualizer:
    """可视化工具：生成数据分析图表"""

    def __init__(self, output_dir: str = 'output'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fig_count = 0

    def _save_fig(self, fig, name: str) -> str:
        self.fig_count += 1
        path = self.output_dir / f"{name}.png"
        fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"[Visualizer] 图表已保存: {path}")
        return str(path)

    def distribution_plot(self, data: pd.DataFrame, column: str, title: str = None) -> str:
        """绘制分布图（直方图 + KDE + 箱线图）"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # 直方图 + KDE
        sns.histplot(data[column], kde=True, ax=axes[0], color='steelblue', edgecolor='white')
        axes[0].set_title(title or f'{column} 分布', fontsize=13)
        axes[0].set_xlabel(column)
        axes[0].set_ylabel('频次')

        # 箱线图
        sns.boxplot(x=data[column], ax=axes[1], color='lightcoral')
        axes[1].set_title(f'{column} 箱线图', fontsize=13)

        plt.tight_layout()
        return self._save_fig(fig, f'dist_{column}')

    def correlation_heatmap(self, data: pd.DataFrame, columns: list = None, title: str = None) -> str:
        """绘制相关性热力图"""
        cols = columns or data.select_dtypes(include=[np.number]).columns.tolist()
        corr = data[cols].corr()

        fig, ax = plt.subplots(figsize=(10, 8))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                    center=0, square=True, ax=ax, linewidths=0.5)
        ax.set_title(title or '变量相关性热力图', fontsize=14)

        plt.tight_layout()
        return self._save_fig(fig, 'correlation_heatmap')

    def scatter_plot(self, data: pd.DataFrame, x: str, y: str,
                     hue: str = None, title: str = None) -> str:
        """绘制散点图"""
        fig, ax = plt.subplots(figsize=(10, 7))
        sns.scatterplot(data=data, x=x, y=y, hue=hue, ax=ax,
                        palette='Set2' if hue else None, alpha=0.7, s=60)
        ax.set_title(title or f'{x} vs {y}', fontsize=14)
        ax.set_xlabel(x, fontsize=12)
        ax.set_ylabel(y, fontsize=12)

        plt.tight_layout()
        return self._save_fig(fig, f'scatter_{x}_vs_{y}')

    def bar_chart(self, data: pd.DataFrame, x: str, y: str = None,
                  title: str = None, top_n: int = None) -> str:
        """绘制柱状图"""
        fig, ax = plt.subplots(figsize=(10, 6))

        if y:
            plot_data = data.nlargest(top_n, y) if top_n else data
            sns.barplot(data=plot_data, x=x, y=y, ax=ax, palette='viridis')
        else:
            counts = data[x].value_counts()
            if top_n:
                counts = counts.head(top_n)
            counts.plot(kind='bar', ax=ax, color='steelblue', edgecolor='white')
            ax.set_ylabel('计数')

        ax.set_title(title or f'{x} 分布', fontsize=14)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        return self._save_fig(fig, f'bar_{x}')

    def time_series_plot(self, data: pd.DataFrame, date_col: str,
                         value_col: str, title: str = None) -> str:
        """绘制时间序列图"""
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(data[date_col], data[value_col], color='steelblue', linewidth=1.5)
        ax.fill_between(data[date_col], data[value_col], alpha=0.1, color='steelblue')
        ax.set_title(title or f'{value_col} 时间趋势', fontsize=14)
        ax.set_xlabel('日期', fontsize=12)
        ax.set_ylabel(value_col, fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        return self._save_fig(fig, f'timeseries_{value_col}')

    def cluster_visualization(self, data: np.ndarray, labels: np.ndarray,
                              title: str = None) -> str:
        """绘制聚类结果散点图（PCA 降维后）"""
        fig, ax = plt.subplots(figsize=(10, 7))
        scatter = ax.scatter(data[:, 0], data[:, 1], c=labels,
                             cmap='Set2', alpha=0.7, s=60, edgecolors='white', linewidth=0.5)
        ax.set_title(title or '聚类分析结果 (PCA)', fontsize=14)
        ax.set_xlabel('主成分 1', fontsize=12)
        ax.set_ylabel('主成分 2', fontsize=12)
        plt.colorbar(scatter, ax=ax, label='簇标签')
        plt.tight_layout()
        return self._save_fig(fig, 'cluster_result')
