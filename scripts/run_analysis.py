"""数据分析示例脚本 — 基于 AI 辅助开发的完整分析流程"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from src.data_processor import DataProcessor
from src.analyzer import Analyzer
from src.visualizer import Visualizer


def generate_sample_data(n=500, seed=42) -> pd.DataFrame:
    """生成模拟数据集（电商用户行为数据）"""
    np.random.seed(seed)

    data = pd.DataFrame({
        'user_id': range(1, n + 1),
        'age': np.random.normal(32, 8, n).astype(int).clip(18, 65),
        'gender': np.random.choice(['男', '女'], n, p=[0.55, 0.45]),
        'city_tier': np.random.choice(['一线', '二线', '三线', '四线及以下'], n, p=[0.3, 0.3, 0.25, 0.15]),
        'registration_days': np.random.exponential(180, n).astype(int).clip(1, 730),
        'total_orders': np.random.poisson(12, n),
        'total_spent': np.abs(np.random.normal(2000, 1200, n)).round(2),
        'avg_order_value': np.abs(np.random.normal(160, 80, n)).round(2),
        'visit_frequency': np.random.exponential(5, n).round(1),
        'satisfaction_score': np.random.choice(range(1, 6), n, p=[0.05, 0.1, 0.25, 0.35, 0.25]),
    })

    # 引入一些真实关联
    data['total_spent'] = (data['total_orders'] * data['avg_order_value'] * np.random.normal(1, 0.1, n)).round(2)
    data['visit_frequency'] = (data['total_orders'] * np.random.normal(0.4, 0.1, n)).round(1).clip(0.5, 50)

    # 少量缺失值
    for col in ['satisfaction_score', 'visit_frequency']:
        mask = np.random.random(n) < 0.03
        data.loc[mask, col] = np.nan

    return data


def main():
    print("=" * 60)
    print("  DataPilot — AI 驱动数据分析示例")
    print("  全程使用 Claude Code + Copilot 辅助开发")
    print("=" * 60)

    # 1. 生成并保存示例数据
    print("\n[Step 1] 生成示例数据集...")
    raw_data = generate_sample_data(500)
    raw_data.to_csv('data/sample_ecommerce.csv', index=False, encoding='utf-8-sig')
    print(f"  数据集: {raw_data.shape[0]} 行 x {raw_data.shape[1]} 列")

    # 2. 数据清洗
    print("\n[Step 2] 数据清洗与预处理...")
    processor = DataProcessor('data/sample_ecommerce.csv')
    processor.load_csv()
    clean_data = processor.clean(handle_missing='fill_median')
    summary = processor.get_summary()
    print(summary[['dtype', 'non_null', 'null_count', 'mean', 'std']].to_string())

    # 3. 统计分析
    print("\n[Step 3] 统计分析...")
    analyzer = Analyzer(clean_data)

    # 描述性统计
    desc = analyzer.descriptive_stats(['age', 'total_orders', 'total_spent', 'avg_order_value'])
    print("\n  描述性统计:")
    print(desc[['mean', 'std', 'median', 'skew']].to_string())

    # 相关性分析
    corr_result = analyzer.correlation_analysis(threshold=0.5)
    print(f"\n  高相关性变量对: {len(corr_result['high_correlations'])} 组")
    for pair in corr_result['high_correlations'][:5]:
        print(f"    {pair['var1']} <-> {pair['var2']}: {pair['correlation']}")

    # 异常值检测
    outlier = analyzer.outlier_detection('total_spent', method='iqr')
    print(f"\n  total_spent 异常值: {outlier['outlier_count']} 个 ({outlier['outlier_ratio']}%)")

    # 聚类分析
    print("\n[Step 4] 聚类分析...")
    cluster_result = analyzer.cluster_analysis(
        columns=['age', 'total_orders', 'total_spent', 'visit_frequency'],
        n_clusters=4
    )
    print(f"  聚类惯性: {cluster_result['inertia']:.2f}")
    print(f"  各簇大小: {cluster_result['cluster_sizes']}")
    print(f"  PCA 解释方差: {cluster_result['explained_variance'].round(3)}")

    # 4. 可视化
    print("\n[Step 5] 生成可视化图表...")
    viz = Visualizer('output')

    viz.distribution_plot(clean_data, 'age', '用户年龄分布')
    viz.distribution_plot(clean_data, 'total_spent', '消费金额分布')
    viz.correlation_heatmap(clean_data, ['age', 'total_orders', 'total_spent',
                                          'avg_order_value', 'visit_frequency', 'satisfaction_score'])
    viz.scatter_plot(clean_data, 'total_orders', 'total_spent', hue='city_tier',
                     title='订单数 vs 消费金额（按城市等级）')
    viz.bar_chart(clean_data, 'city_tier', title='用户城市等级分布')
    viz.cluster_visualization(cluster_result['pca_components'], cluster_result['labels'],
                              '用户聚类分析 (K=4)')

    # 5. 生成分析报告摘要
    print("\n[Step 6] 生成分析报告...")
    report = f"""# 数据分析报告

## 数据概览
- 样本量: {clean_data.shape[0]} 条
- 变量数: {clean_data.shape[1]} 个
- 时间范围: 模拟电商用户行为数据

## 关键发现

### 1. 用户画像
- 平均年龄: {clean_data['age'].mean():.1f} 岁
- 男女比例: {clean_data['gender'].value_counts().to_dict()}
- 城市分布: {clean_data['city_tier'].value_counts().to_dict()}

### 2. 消费行为
- 平均订单数: {clean_data['total_orders'].mean():.1f} 单
- 平均消费金额: {clean_data['total_spent'].mean():.0f} 元
- 平均客单价: {clean_data['avg_order_value'].mean():.0f} 元
- 满意度均值: {clean_data['satisfaction_score'].mean():.2f} / 5

### 3. 相关性发现
- 订单数与消费金额强正相关 (r={corr_result['high_correlations'][0]['correlation']})
- 访问频率与订单数显著相关

### 4. 用户聚类
通过 K-Means 聚类将用户分为 {len(cluster_result['cluster_sizes'])} 个群体:
{chr(10).join(f'  - 群体 {k}: {v} 人' for k, v in sorted(cluster_result['cluster_sizes'].items()))}

### 5. 异常值
- total_spent 中检测到 {outlier['outlier_count']} 个异常值 ({outlier['outlier_ratio']}%)

## 分析工具
- 开发工具: Claude Code + GitHub Copilot
- 分析框架: pandas + scikit-learn + seaborn
- 全流程 AI 辅助完成
"""

    report_path = Path('output/analysis_report.md')
    report_path.write_text(report, encoding='utf-8')
    print(f"  报告已保存: {report_path}")

    print("\n" + "=" * 60)
    print("  分析完成！输出文件在 output/ 目录下")
    print("=" * 60)


if __name__ == '__main__':
    main()
