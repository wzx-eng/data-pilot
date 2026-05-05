"""统计分析模块"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


class Analyzer:
    """数据分析器：提供统计分析和机器学习分析能力"""

    def __init__(self, data: pd.DataFrame):
        self.data = data
        self.results = {}

    def descriptive_stats(self, columns: list = None) -> pd.DataFrame:
        """描述性统计分析"""
        cols = columns or self.data.select_dtypes(include=[np.number]).columns.tolist()
        stats = self.data[cols].describe().T
        stats['median'] = self.data[cols].median()
        stats['skew'] = self.data[cols].skew()
        stats['kurtosis'] = self.data[cols].kurtosis()
        self.results['descriptive'] = stats
        return stats

    def correlation_analysis(self, method='pearson', threshold=0.7) -> dict:
        """相关性分析"""
        numeric_data = self.data.select_dtypes(include=[np.number])
        corr_matrix = numeric_data.corr(method=method)

        # 找出高相关性变量对
        high_corr = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i + 1, len(corr_matrix.columns)):
                if abs(corr_matrix.iloc[i, j]) >= threshold:
                    high_corr.append({
                        'var1': corr_matrix.columns[i],
                        'var2': corr_matrix.columns[j],
                        'correlation': round(corr_matrix.iloc[i, j], 4)
                    })

        result = {
            'matrix': corr_matrix,
            'high_correlations': sorted(high_corr, key=lambda x: abs(x['correlation']), reverse=True)
        }
        self.results['correlation'] = result
        return result

    def distribution_analysis(self, column: str, bins=30) -> dict:
        """单列分布分析"""
        series = self.data[column].dropna()

        result = {
            'column': column,
            'count': len(series),
            'mean': round(series.mean(), 4),
            'median': round(series.median(), 4),
            'std': round(series.std(), 4),
            'skewness': round(series.skew(), 4),
            'kurtosis': round(series.kurtosis(), 4),
            'percentiles': {
                '5%': round(series.quantile(0.05), 4),
                '25%': round(series.quantile(0.25), 4),
                '50%': round(series.quantile(0.50), 4),
                '75%': round(series.quantile(0.75), 4),
                '95%': round(series.quantile(0.95), 4),
            },
            'histogram': np.histogram(series, bins=bins)
        }

        if result['skewness'] > 1:
            result['distribution_type'] = '右偏分布'
        elif result['skewness'] < -1:
            result['distribution_type'] = '左偏分布'
        else:
            result['distribution_type'] = '近似对称分布'

        return result

    def cluster_analysis(self, columns: list = None, n_clusters=3) -> dict:
        """K-Means 聚类分析"""
        cols = columns or self.data.select_dtypes(include=[np.number]).columns.tolist()
        X = self.data[cols].dropna()

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)

        # PCA 降维用于可视化
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)

        result = {
            'labels': labels,
            'centers': kmeans.cluster_centers_,
            'inertia': kmeans.inertia_,
            'pca_components': X_pca,
            'explained_variance': pca.explained_variance_ratio_,
            'cluster_sizes': pd.Series(labels).value_counts().to_dict()
        }
        self.results['cluster'] = result
        return result

    def outlier_detection(self, column: str, method='iqr', factor=1.5) -> dict:
        """异常值检测"""
        series = self.data[column].dropna()

        if method == 'iqr':
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - factor * iqr
            upper = q3 + factor * iqr
            outliers = series[(series < lower) | (series > upper)]
        elif method == 'zscore':
            z_scores = np.abs((series - series.mean()) / series.std())
            outliers = series[z_scores > factor]
            lower = series.mean() - factor * series.std()
            upper = series.mean() + factor * series.std()

        result = {
            'column': column,
            'method': method,
            'lower_bound': round(lower, 4),
            'upper_bound': round(upper, 4),
            'outlier_count': len(outliers),
            'outlier_ratio': round(len(outliers) / len(series) * 100, 2),
            'outlier_values': outliers.tolist()[:20]
        }
        return result
