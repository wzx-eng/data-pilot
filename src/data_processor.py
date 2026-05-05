"""数据清洗与预处理模块"""

import pandas as pd
import numpy as np
from pathlib import Path


class DataProcessor:
    """数据处理器：负责数据加载、清洗和预处理"""

    def __init__(self, data_path: str):
        self.data_path = Path(data_path)
        self.raw_data = None
        self.clean_data = None

    def load_csv(self, **kwargs) -> pd.DataFrame:
        """加载 CSV 数据文件"""
        self.raw_data = pd.read_csv(self.data_path, **kwargs)
        print(f"[DataProcessor] 已加载数据: {self.raw_data.shape[0]} 行, {self.raw_data.shape[1]} 列")
        return self.raw_data

    def load_excel(self, sheet_name=0, **kwargs) -> pd.DataFrame:
        """加载 Excel 数据文件"""
        self.raw_data = pd.read_excel(self.data_path, sheet_name=sheet_name, **kwargs)
        print(f"[DataProcessor] 已加载数据: {self.raw_data.shape[0]} 行, {self.raw_data.shape[1]} 列")
        return self.raw_data

    def clean(self, df: pd.DataFrame = None, drop_duplicates=True,
              handle_missing='drop', missing_threshold=0.5) -> pd.DataFrame:
        """清洗数据：去重、处理缺失值、类型优化"""
        data = df.copy() if df is not None else self.raw_data.copy()

        if data is None:
            raise ValueError("没有可清洗的数据，请先加载数据")

        # 去重
        if drop_duplicates:
            before = len(data)
            data = data.drop_duplicates()
            dropped = before - len(data)
            if dropped > 0:
                print(f"[DataProcessor] 去除重复行: {dropped} 条")

        # 处理高缺失率列
        missing_ratio = data.isnull().mean()
        high_missing_cols = missing_ratio[missing_ratio > missing_threshold].index.tolist()
        if high_missing_cols:
            data = data.drop(columns=high_missing_cols)
            print(f"[DataProcessor] 移除高缺失率列(>{missing_threshold*100}%): {high_missing_cols}")

        # 处理缺失值
        if handle_missing == 'drop':
            data = data.dropna()
        elif handle_missing == 'fill_mean':
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            data[numeric_cols] = data[numeric_cols].fillna(data[numeric_cols].mean())
        elif handle_missing == 'fill_median':
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            data[numeric_cols] = data[numeric_cols].fillna(data[numeric_cols].median())

        self.clean_data = data
        print(f"[DataProcessor] 清洗完成: {data.shape[0]} 行, {data.shape[1]} 列")
        return data

    def get_summary(self, df: pd.DataFrame = None) -> pd.DataFrame:
        """获取数据摘要统计信息"""
        data = df if df is not None else self.clean_data
        if data is None:
            raise ValueError("没有可分析的数据")

        summary = pd.DataFrame({
            'dtype': data.dtypes,
            'non_null': data.count(),
            'null_count': data.isnull().sum(),
            'null_pct': (data.isnull().sum() / len(data) * 100).round(2),
            'unique': data.nunique(),
        })

        # 为数值列添加统计信息
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            summary.loc[col, 'mean'] = round(data[col].mean(), 4)
            summary.loc[col, 'std'] = round(data[col].std(), 4)
            summary.loc[col, 'min'] = data[col].min()
            summary.loc[col, 'max'] = data[col].max()

        return summary

    def export(self, df: pd.DataFrame, output_path: str, format='csv'):
        """导出处理后的数据"""
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        if format == 'csv':
            df.to_csv(output, index=False, encoding='utf-8-sig')
        elif format == 'excel':
            df.to_excel(output, index=False)
        elif format == 'parquet':
            df.to_parquet(output, index=False)

        print(f"[DataProcessor] 数据已导出: {output}")
