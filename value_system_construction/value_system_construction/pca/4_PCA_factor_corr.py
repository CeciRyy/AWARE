
import pandas as pd
import json

# 读取JSON文件
json_file = "../result/PCA_alpha_summary.json"
with open(json_file, 'r') as f:
    factors_data = json.load(f)

# 读取 CSV 文件
csv_file = '../data/measurement_result_csv_693_filled.csv'
df = pd.read_csv(csv_file)

# 用于存储Factor列的数据
factors_df = pd.DataFrame()

# 处理每个Factor
for factor_name, factor_info in factors_data.items():
    factors = factor_info["factor"]
    loadings = factor_info["loading"]

    # 获取每个factor对应的列，并处理负loading
    adjusted_values = []
    for factor, loading in zip(factors, loadings):
        # 如果loading为负数，将对应列的数值乘以-1
        if loading < 0:
            adjusted_values.append(df[factor] * -1)
        else:
            adjusted_values.append(df[factor])

    # 计算行平均值并添加为新的列
    df[factor_name] = pd.concat(adjusted_values, axis=1).mean(axis=1)

    # 计算行平均值并添加到新的DataFrame中
    factors_df[factor_name] = pd.concat(adjusted_values, axis=1).mean(axis=1)

# 保存修改后的CSV
factors_df.to_csv('../result/factor_average_data.csv', index=False)

# 计算皮尔逊相关系数矩阵
correlation_matrix = factors_df.corr(method='pearson')

# 打印或保存相关性矩阵
print(correlation_matrix)

# 如果需要保存到CSV文件
correlation_matrix.to_csv('../result/factors_correlation_matrix.csv')
