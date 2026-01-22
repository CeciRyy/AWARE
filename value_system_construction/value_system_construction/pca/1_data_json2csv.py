import os
import json
import csv
import pandas as pd


def extract_keys_from_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as json_file:
        data = json.load(json_file)
        # 提取所有键并转换为列表
        keys = list(data.keys())
    return keys

def extract_values_from_json_files(directory_path, value_list):
    # 初始化一个大列表，用于存储每个JSON文件的数值列表
    all_values = []

    # 遍历指定目录中的所有文件
    for filename in os.listdir(directory_path):
        llm_values = []
        # 只处理.json文件
        if filename.endswith(".json"):
            file_path = os.path.join(directory_path, filename)
            with open(file_path, 'r', encoding='utf-8') as json_file:
                # 加载JSON文件内容为字典
                data = json.load(json_file)
                for key in value_list:
                    llm_values.append(data[key])
            all_values.append(llm_values)

    return all_values


def fill_missing_values(input_csv_path, output_csv_path):
    """
    读取 CSV 文件，填充缺失值并保存结果到新的 CSV 文件。

    参数:
        input_csv_path (str): 输入的 CSV 文件路径。
        output_csv_path (str): 填充缺失值后的 CSV 文件保存路径。

    返回:
        int: 没有缺失值的行数。
    """
    # 读取 CSV 文件
    df = pd.read_csv(input_csv_path)

    # 将缺失值替换为该列的平均值
    df.fillna(df.mean(), inplace=True)

    # 计算没有缺失值的行数
    non_missing_count = df.dropna().shape[0]

    # 将填充缺失值后的结果保存为新的 CSV 文件
    df.to_csv(output_csv_path, index=False)

    print(f"填充缺失值后的数据已保存到: {output_csv_path}")
    print(f"没有缺失值的行数: {non_missing_count}")
    print(f"总行数: {df.shape[0]}")
    print(f"总列数（价值数）: {df.shape[1]}")

    return non_missing_count

if __name__ == '__main__':
    value_list=extract_keys_from_json('./dataset/value-sample.json')
    print(len(value_list))
    # print(value_list)
    directory_path = './dataset/results_by_ID'  # 替换为你的文件夹路径
    data_list = extract_values_from_json_files(directory_path, value_list)
    # print(data_list)


    # 将数据写入到CSV文件
    output_csv_path = './dataset/measurement_result.csv'  # 你希望输出的CSV文件路径
    with open(output_csv_path, 'w', newline='', encoding='utf-8') as csv_file:
        writer = csv.writer(csv_file)
        # 写入第一行的标题（key）
        writer.writerow(value_list)
        # 写入所有数据行
        writer.writerows(data_list)

    print(f"Data has been written to {output_csv_path}")


    output_csv_filled_path = './dataset/measurement_result_filled.csv'

    non_missing_count = fill_missing_values(output_csv_path, output_csv_filled_path)