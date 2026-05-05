# DataPilot - AI 驱动的数据分析工具集

基于 AI 大模型辅助开发的数据分析项目，利用 Claude Code、GitHub Copilot 等 AI 工具提升数据分析效率。

## 项目简介

DataPilot 是一套数据分析工具集，旨在将 AI 能力融入数据分析全流程：

- **数据采集与清洗**：自动化处理多源异构数据
- **探索性数据分析**：快速生成统计分析与可视化
- **分析报告生成**：AI 辅助生成结构化分析报告

## 技术栈

- Python 3.10+
- pandas / numpy — 数据处理
- matplotlib / seaborn — 数据可视化
- scikit-learn — 机器学习分析
- Claude Code — AI 辅助编程（核心开发工具）
- GitHub Copilot — 代码补全辅助

## 项目结构

```
├── src/
│   ├── data_processor.py    # 数据清洗与预处理
│   ├── analyzer.py          # 统计分析模块
│   └── visualizer.py        # 可视化模块
├── scripts/
│   └── run_analysis.py      # 分析入口脚本
├── data/                    # 数据目录
├── output/                  # 分析结果输出
├── requirements.txt
└── README.md
```

## 快速开始

```bash
conda activate research
pip install -r requirements.txt
python scripts/run_analysis.py
```

## 开发说明

本项目全程使用 AI 工具辅助开发：
- **Claude Code**：用于核心算法编写、代码重构、bug 修复
- **GitHub Copilot**：用于代码补全和快速原型
- **ChatGPT**：用于分析方法论探讨和文档撰写

## License

MIT
