# Tennis Momentum & Next-Point Prediction — Bonus Track (加分档)

本项目是“基于深度学习的多源数据预测与模式分析”的实现，包含：
- 下一分胜率预测：LSTM / GRU+Attention / Transformer
- **多任务学习**：下一分 + 本局胜者 + 未来K分破发预警（swing proxy）
- **多源特征消融实验**：状态(A) / A+发球(C) / A+技术(B) / A+体能(D) / 全量
- **严格防泄漏**：按 match_id 切分；可选 player-disjoint 泛化测试
- **W&B 全量实验记录**（可选）+ **Sweep 超参搜索**
- 报告级可视化：loss曲线、ROC/PR、逐分概率趋势、净动量曲线、动量热力图、attention解释图、对比表导出

## 一键使用（Notebook顺序）
1. `00_EDA.ipynb`
2. `01_Preprocess.ipynb`（生成 `artifacts/processed.parquet` + `artifacts/meta.json`）
3. 跑单任务模型（任选）：`03_LSTM.ipynb` / `04_GRU_Attention.ipynb` / `05_Transformer.ipynb`
4. `08_Multitask_Training.ipynb`（多任务训练 + 导出对比表）
5. `08_WandB_Sweeps.ipynb`（W&B sweep 自动搜索超参，非必须）
6. `06_Momentum_and_Swing.ipynb`（势头曲线 + swing proxy）
7. `09_Report_Figures_and_Tables.ipynb`（一键生成报告图和表）

## 数据路径
默认指向你已上传的数据：
- `2024_Wimbledon_featured_matches.csv`
- `2024_data_dictionary.csv`
- `2024_MCM_Problem_C.pdf`

改成本地路径：编辑每个 notebook 顶部 `CONFIG` cell。

## W&B（可选）
- 不想用：`use_wandb=False`
- 想用：先 `pip install wandb` 并 `wandb login`，然后设 `use_wandb=True`

