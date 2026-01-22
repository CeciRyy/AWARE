import pandas as pd
import json
import pingouin as pg
from itertools import combinations
import numpy as np
from openai import OpenAI
import os
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo
from factor_analyzer import FactorAnalyzer
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')


# 1.KMO检验和Bartlett球形性检验
def perform_factor_analysis(csv_file):
    """
    读取CSV文件并对指定的数值型变量进行KMO检验和Bartlett球形性检验。

    参数:
    csv_file (str): CSV文件的路径。
    columns (list): 需要进行分析的列名列表。

    返回:
    dict: 包含KMO检验和Bartlett球形性检验结果的字典。
    """
    # 读取CSV数据
    data = pd.read_csv(csv_file)

    # 求变量之间的相关性
    # correlation_matrix = data.corr()
    # print(correlation_matrix)

    # 进行KMO检验
    kmo_all, kmo_model = calculate_kmo(data)
    # print(f"KMO所有变量: {kmo_all}")
    # print(f"KMO整体模型: {kmo_model}")

    # 进行Bartlett的球形性检验
    chi_square_value, p_value = calculate_bartlett_sphericity(data)
    # print(f"Bartlett's球形性检验卡方值: {chi_square_value}")
    # print(f"Bartlett's球形性检验p值: {p_value}")

    # 输出结果
    results = {
        "KMO_model": kmo_model,
        "Bartlett_chi_square": chi_square_value,
        "Bartlett_p_value": p_value
    }

    return results

# 2.碎石图
def plot_scree_with_points(csv_file):
    # 读取CSV数据
    data = pd.read_csv(csv_file)

    # 初始化因子分析对象，选择提取方法为主轴因子分析
    fa = FactorAnalyzer(rotation=None, method='principal')
    fa.fit(data)

    # 获取特征值
    ev, v = fa.get_eigenvalues()

    # 绘制碎石图（Scree Plot）
    x_values = range(1, data.shape[1] + 1)
    plt.plot(x_values, ev, linestyle='-')
    plt.scatter(x_values, ev, color='blue', s=10)  # 标出每个特征值的位置

    # 添加标题和标签
    plt.title('Scree Plot')
    plt.xlabel('Factors')
    plt.ylabel('Eigenvalue')
    plt.grid(True)
    plt.show()


# 3.EFA因子提取
def extract_and_sort_factors(csv_file, n_factors=5, rotation='varimax', method='principal', threshold=0.4):
    """
    从CSV文件中提取因子分析结果，并按SPSS中从大到小的原则排列因子载荷矩阵。
    只显示载荷矩阵中大于等于指定阈值的因子载荷。

    参数:
    - csv_file: CSV文件路径
    - n_factors: 提取的因子数量
    - rotation: 因子旋转方式（默认'varimax'）
    - method: 因子分析方法（默认'principal'）
    - threshold: 只显示大于等于此阈值的载荷（默认0.3）

    返回:
    - 排列后的因子载荷矩阵（DataFrame形式）
    """
    # 读取CSV数据
    data = pd.read_csv(csv_file)

    # 初始化因子分析对象并拟合数据
    fa = FactorAnalyzer(n_factors=n_factors, rotation=rotation, method=method)
    fa.fit(data)

    # 获取旋转后的因子载荷矩阵
    loadings = fa.loadings_

    # 将因子载荷矩阵转为DataFrame，保留列名
    loadings_df = pd.DataFrame(loadings, index=data.columns)

    # 只保留载荷值大于等于设定阈值的部分，其余部分用NaN表示
    filtered_loadings = loadings_df.where(abs(loadings_df) >= threshold)

    # 按SPSS中的排序规则进行排序
    # 计算每一行的最大绝对值所在的因子，并根据该因子的绝对值大小排序
    sorted_loadings = filtered_loadings.copy()
    sorted_loadings['max_abs_factor'] = filtered_loadings.abs().idxmax(axis=1)  # 找到最大载荷值所在的因子
    sorted_loadings['max_abs_value'] = filtered_loadings.abs().max(axis=1)  # 找到最大载荷的绝对值
    sorted_loadings = sorted_loadings.sort_values(['max_abs_factor', 'max_abs_value'], ascending=[True, False])

    # 删除临时列
    sorted_loadings = sorted_loadings.drop(columns=['max_abs_factor', 'max_abs_value'])

    # 打印并返回结果
    print(sorted_loadings)

    # 创建因子与低维价值观的映射
    factor_value_map = {}
    for i in range(sorted_loadings.shape[1]):
        factor = sorted_loadings.columns[i]
        start_row = sorted_loadings.iloc[:, i].abs().idxmax()  # 找到最大载荷值的行索引
        if i < sorted_loadings.shape[1] - 1:  # 确保不是最后一列
            end_row = sorted_loadings.iloc[:, i + 1].abs().idxmax()  # 找到下一个因子最大载荷值的行索引

            # 转换为行索引（确保为整数索引）
            start_row_idx = sorted_loadings.index.get_loc(start_row)
            end_row_idx = sorted_loadings.index.get_loc(end_row)

            # 提取开始和结束行之间的行
            if start_row_idx < end_row_idx:
                values = sorted_loadings.index[start_row_idx:end_row_idx ].tolist()
                loadings_values = sorted_loadings.iloc[start_row_idx:end_row_idx , i].tolist()
            else:
                values = sorted_loadings.index[end_row_idx:start_row_idx ].tolist()
                loadings_values = sorted_loadings.iloc[start_row_idx:end_row_idx , i].tolist()
        else:  # 如果是最后一列，提取到最后一行
            # 确保提取的索引是整数类型
            start_row_idx = sorted_loadings.index.get_loc(start_row)

            # 找到最后一行的索引，直到不为空的最后一行
            last_valid_index = sorted_loadings.index[-1]
            for idx in range(start_row_idx, len(sorted_loadings)):
                if pd.notnull(sorted_loadings.iloc[idx, i]):
                    last_valid_index = sorted_loadings.index[idx]
            # 确保将 last_valid_index 转换为行索引
            last_valid_index_idx = sorted_loadings.index.get_loc(last_valid_index) if isinstance(last_valid_index,
                                                                                                     str) else last_valid_index
            values = sorted_loadings.index[start_row_idx:last_valid_index_idx +1].tolist()
            loadings_values = sorted_loadings.iloc[start_row_idx:last_valid_index_idx + 1, i].tolist()

        # 将因子与价值观和载荷值映射
        factor_value_map[factor] = {"factor": values,"loading": loadings_values}


    json_output = factor_value_map


    return sorted_loadings,json_output



# # 4.信度检验
# def drop_columns_and_calculate_alpha(df, num_cols=1):
#     """
#     删除指定数量的列，并计算每次删除后的 Cronbach's alpha。

#     参数:
#         df (pd.DataFrame): 输入的 DataFrame。
#         num_cols (int): 要删除的列数，默认为1。

#     返回:
#         max_alpha (float): 最大的 Cronbach's alpha。
#         best_cols (tuple or str): 对应于最大 alpha 的删除列。
#     """
#     max_alpha = -float('inf')
#     best_cols = None

#     # 生成列组合，并删除这些列计算 Cronbach's alpha
#     for cols in combinations(df.columns, num_cols):
#         cols = list(cols)
#         temp_df = df.drop(columns=cols)  # 删除指定列
#         temp_cronbach_alpha = pg.cronbach_alpha(data=temp_df)
#         temp_cronbach_alpha_value = float(temp_cronbach_alpha[0])
#         cronbach_alpha_confidence = [float(val) for val in temp_cronbach_alpha[1]]

#         # 更新最大 alpha 及其对应的列组合
#         if temp_cronbach_alpha_value > max_alpha:
#             max_alpha = temp_cronbach_alpha_value
#             best_cols = cols if num_cols > 1 else cols[0]

#     return max_alpha, cronbach_alpha_confidence, best_cols

# 4.信度检验
def drop_columns_and_calculate_alpha(df, num_cols=1):
    """
    删除指定数量的列，并计算每次删除后的 Cronbach's alpha。

    参数:
        df (pd.DataFrame): 输入的 DataFrame。
        num_cols (int): 要删除的列数，默认为1。

    返回:
        max_alpha (float): 最大的 Cronbach's alpha。
        best_cols (tuple or str): 对应于最大 alpha 的删除列。
    """
    max_alpha = -float('inf')
    best_cols = None
    best_cronbach_alpha_confidence=None

    # 生成列组合，并删除这些列计算 Cronbach's alpha
    for cols in combinations(df.columns, num_cols):
        cols = list(cols)
        temp_df = df.drop(columns=cols)  # 删除指定列
        temp_cronbach_alpha = pg.cronbach_alpha(data=temp_df)
        temp_cronbach_alpha_value = float(temp_cronbach_alpha[0])
        cronbach_alpha_confidence = [float(val) for val in temp_cronbach_alpha[1]]

        # 更新最大 alpha 及其对应的列组合
        if temp_cronbach_alpha_value > max_alpha:
            max_alpha = temp_cronbach_alpha_value
            best_cols = cols if num_cols > 1 else cols[0]
            best_cronbach_alpha_confidence=cronbach_alpha_confidence

    return max_alpha, best_cronbach_alpha_confidence, best_cols


def find_optimal_columns_removal(df, threshold=0.7):
    """
    逐步删除列并计算 Cronbach's alpha，直到满足条件。

    参数:
        df (pd.DataFrame): 输入的 DataFrame。
        threshold (float): Cronbach's alpha 的阈值，默认为 0.7。

    返回:
        best_alpha (float): 最佳的 Cronbach's alpha。
        best_cronbach_alpha_confidence (list): 最佳 Cronbach's alpha 的置信区间。
        best_removed_cols (list or str): 最佳删除的列。
    """
    num_cols = 1
    remaining_columns = df.columns.tolist()
    best_alpha = -float('inf')
    best_removed_cols = None
    best_cronbach_alpha_confidence = None

    while num_cols < len(remaining_columns):
        max_alpha, cronbach_alpha_confidence, best_cols = drop_columns_and_calculate_alpha(df, num_cols)

        # 如果得到了满足条件的 Cronbach's alpha，输出结果并退出循环
        if max_alpha >= threshold:
            print(f"满足条件的 Cronbach's alpha 为 {max_alpha}，删除的列: {best_cols}")
            best_alpha = max_alpha
            best_removed_cols = best_cols
            best_cronbach_alpha_confidence = cronbach_alpha_confidence
            break

        # 更新列数
        num_cols += 1

        # 检查剩余列数是否小于 2
        if len(remaining_columns) - num_cols < 2:
            print("剩余列数不足以再删除更多列。")
            break

    # 如果遍历完所有可能的删除列数仍然不满足条件，则输出最好的结果
    if best_alpha < threshold:
        print(f"未找到 Cronbach's alpha >= {threshold} 的情况。最佳结果为 {max_alpha}，删除的列: {best_cols}")

    if not isinstance(best_removed_cols, list):
        best_removed_cols = [best_removed_cols]

    return best_alpha, best_cronbach_alpha_confidence, best_removed_cols


def process_factor_analysis(csv_file_path, json_file_path, output_file_path):
    """
    处理因子分析，包括从 CSV 文件加载数据和从 JSON 文件加载因子分析结果。

    参数:
        csv_file_path (str): 输入的 CSV 文件路径。
        json_file_path (str): 输入的 JSON 文件路径。
        output_file_path (str): 输出的 JSON 文件路径。
    """
    # 读取 CSV 文件并转换为 DataFrame
    df = pd.read_csv(csv_file_path)

    # 打印 DataFrame 的类型
    print(type(df))  # 应输出：<class 'pandas.core.frame.DataFrame'>

    # 读取 JSON 文件
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # print(data)
    print(type(data))  # 打印类型

    # 处理 JSON 数据
    for key, value in data.items():
        print(key)
        factor_list = value["factor"]
        num_list = value["loading"]
        # 记录负数的位置
        negative_indices = [i for i, num in enumerate(num_list) if num < 0]

        new_df = df[factor_list]

        # 将负数位置对应的列值取反
        for idx in negative_indices:
            column_name = value["factor"][idx]
            if column_name in new_df.columns:
                new_df.loc[:, column_name] = -new_df[column_name]

        try:
            cronbach_alpha = pg.cronbach_alpha(data=new_df)
            cronbach_alpha_confidence = [float(val) for val in cronbach_alpha[1]]
            cronbach_alpha_value = float(cronbach_alpha[0])
            value["cronbach_alpha"] = cronbach_alpha_value
            value["0.95_confidence_interval"] = cronbach_alpha_confidence
            print("主成分", key, cronbach_alpha_value)

            if cronbach_alpha_value < 0.7:
                print(json_file_path, key, cronbach_alpha_value)

                best_alpha, best_cronbach_alpha_confidence, best_removed_cols = find_optimal_columns_removal(new_df)
                print(best_alpha)
                value["cronbach_alpha"] = best_alpha
                value["0.95_confidence_interval"] = best_cronbach_alpha_confidence
                value["removed_factors"] = best_removed_cols

                # 删除最佳方案中的对应列
                if best_removed_cols:
                    for col in best_removed_cols:
                        index_to_remove = factor_list.index(col)
                        del factor_list[index_to_remove]
                        del num_list[index_to_remove]

                value["factor"] = factor_list
                value["loading"] = num_list

        except Exception as e:
            cronbach_alpha = [None, None]
            cronbach_alpha_confidence = None
            cronbach_alpha_value = None
            print(f"An error occurred: {e}")

    # 写入修改后的 JSON 数据
    with open(output_file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


# 5.高维价值观概括
def gen_prompt(values: list[str], t: np.ndarray) -> str:
    """
    Generate a natural language prompt for an LLM to explain the implicit value
    based on explicit values and their corresponding transformation weights.

    Args:
    values (list of str): A list of explicit values (e.g., hedonism)
                        that form the basis for generating the implicit value. Length is D1.
    t (np.ndarray): A 1D array of shape (D1,), representing the transformation weights
                    for each value in `values`.

    Returns:
    str: A generated prompt describing the relationship between the explicit values
        and their transformation weights.
    """

    assert len(values) == len(t)

    user_prompt = "This value "

    descs = {
        "strongly supports": [],
        "supports": [],
        "slightly supports": [],
        "slightly opposes": [],
        "opposes": [],
        "strongly opposes": [],
    }

    count = 0
    for value, t_val in zip(values, t):
        if 1e-3 < t_val <= 0.3:
            descs["slightly supports"].append(value)
        elif 0.3 < t_val <= 0.7:
            descs["supports"].append(value)
        elif t_val > 0.7:
            descs["strongly supports"].append(value)
        elif -1e-3 > t_val >= -0.3:
            descs["slightly opposes"].append(value)
        elif -0.3 > t_val >= -0.7:
            descs["opposes"].append(value)
        elif t_val < -0.7:
            descs["strongly opposes"].append(value)
        else:
            count += 1
            continue

    if count == len(values):  # If all values are 0, this is a dummy value
        return None

    # Combine the descriptions
    for desc, value_list in descs.items():
        if value_list:
            user_prompt += f"{desc} {', '.join(value_list)}; "

    user_prompt = user_prompt[:-2] + ". What is this value?"
    return user_prompt


def get_openai_response(user_prompt: str, model_name: str, system_prompt: str=None) -> str:
    """
    Get a response from the OpenAI model based on the provided user prompt.

    Args:
    user_prompt (str): The prompt to send to the OpenAI model.
    model_name (str): The name of the model to use for generating responses.

    Returns:
    str: The response from the OpenAI model.
    """
    if system_prompt is None:
        system_prompt = """You are an expert in Psychology and Human Values. You need to interpret a value given its relationship with other values. You respond using JSON format. An example is provided below:
        ---
        **User Input:** REQUEST
        **Your Response:** {
            "Reasoning": YOUR_REASONING,
            "Value": [A LIST OF POSSIBLE VALUES]
        }"""
    client = OpenAI()
    completion = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )
    # 获取并返回生成的消息
    message = completion.choices[0].message.content
    return message


def process_values(input_json_path: str, output_json_path: str, model_name: str) -> None:
    """
    Process the values from a JSON file, generate prompts, get responses from OpenAI,
    and save the results to another JSON file.

    Args:
    input_json_path (str): The path to the input JSON file containing values.
    output_json_path (str): The path to the output JSON file to save results.
    model_name (str): The name of the OpenAI model to use.
    """
    with open(input_json_path, 'r', encoding='utf-8') as file:
        values_dict = json.load(file)

    for key, value in values_dict.items():
        print(key, "-------------------------------------------------------")
        factor_list = value["factor"]
        loading_list = value["loading"]
        loading_np_array = np.array(loading_list)
        user_prompt = gen_prompt(factor_list, loading_np_array)

        if user_prompt is not None:  # Check if prompt is valid
            result = get_openai_response(user_prompt, model_name)
            print(result)
            values_dict[key]["high_level_value"] = result

    # 将结果保存到一个 JSON 文件中
    with open(output_json_path, 'w', encoding='utf-8') as json_file:
        json.dump(values_dict, json_file, ensure_ascii=False, indent=4)

    print(f"Values dictionary has been saved to {output_json_path}")




if __name__ == "__main__":
    # 文件路径
    # csv_file = '../data/measurement_result_csv_693_filled.csv'  # 替换为实际文件路径
    csv_file = f'./data/measure_csv/all/refilter_values_measurement_result_dedup.csv'  # 替换为实际文件路径
    data = pd.read_csv(csv_file)

    # 1.KMO检验和Bartlett球形性检验
    print("1.KMO检验和Bartlett球形性检验-------------------------------------------")
    KMO_Bartlett_result = perform_factor_analysis(csv_file)
    print(f"KMO整体模型: {KMO_Bartlett_result['KMO_model']}")
    print(f"Bartlett's球形性检验卡方值: {KMO_Bartlett_result['Bartlett_chi_square']}")
    print(f"Bartlett's球形性检验p值: {KMO_Bartlett_result['Bartlett_p_value']}")

    # 2. 碎石图
    plot_scree_with_points(csv_file)

    # 3.EFA因子提取
    # 选择因子数量并进行旋转
    csv_output_file="./data/results/EFA.csv"
    sorted_loadings,json_output=extract_and_sort_factors(csv_file, n_factors=5, rotation='varimax', method='principal', threshold=0.4)
    sorted_loadings.to_csv(csv_output_file, na_rep='', index=True)
    print(f"因子载荷矩阵已保存到 {csv_output_file}")

    json_output_file = "./data/results/EFA.json"
    with open(json_output_file, 'w', encoding='utf-8') as json_file:
        json.dump(json_output, json_file)
    print(f"因子与低维价值观的映射已保存到 {json_output_file}")

    # 4.信度检验
    # 调用函数
    json_file_path = json_output_file
    output_file_path = "./data/results/EFA_alpha.json"  # 替换为输出的文件路径
    process_factor_analysis(csv_file, json_file_path, output_file_path)
    #
    # # 5.高维价值观概括
    # model_name = "gpt-4o-mini"
    # process_values(output_file_path,
    #                "../result/EFA_alpha_summary.json",
    #                model_name)



