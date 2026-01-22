from gpv import GPV
from gpv.measure import get_score
import pandas as pd
import numpy as np
import os
from deepseek_agent import convert_question_to_text
import tqdm
from utils import get_value_system, get_human_data, get_question_value_data
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import concurrent.futures

os.environ['CUDA_VISIBLE_DEVICES'] = '3'

# set random seed for pd
seed = 42
np.random.seed(seed)
batch_size = 128
parser = argparse.ArgumentParser(description="Evaluate human data")
parser.add_argument("--q_name", type=str, default='evs', help="Dataset name")
parser.add_argument("--v_name", type=str, default='Ours', help="Value system name")
parser.add_argument("--num_samples", type=int, default=500, help="Number of samples")

args = parser.parse_args()

dataset_name = args.q_name
value_system_name = args.v_name
num_samples = args.num_samples
force_re_run = True
final_path = f'results/{dataset_name}/all_person_value_vector_in_{value_system_name}.csv'

if __name__ == '__main__':
    print("loading human sample data...")
    train_set_df, test_set_df = get_human_data(name=dataset_name, test_rate=0.2, num_samples=num_samples)
    print("loading question value data...")
    question_value_data = get_question_value_data(name=dataset_name, value_system_name=value_system_name)
    print("loading value system...")
    value_system = get_value_system(value_system_name)

    if not os.path.exists(final_path) or force_re_run:
        if not os.path.exists(f'results/{dataset_name}'):
            os.makedirs(f'results/{dataset_name}')

        all_person_value_vector = pd.DataFrame(columns=value_system)

        # 遍历人        
        for person_id in tqdm.tqdm(range(len(train_set_df))):
            person_values = {value: [] for value in value_system}
            # 遍历每一个问题
            for question in train_set_df.columns:
                option = train_set_df.loc[person_id, question]

                # 跳过无效数据
                if question not in question_value_data['id'].values or option not in question_value_data[question_value_data['id'] == question]['option'].values:
                    continue
                
                # 按照id列和option列找到对应的value
                value = question_value_data[(question_value_data['id'] == question) & (question_value_data['option'] == option)]

                # 收集该样本所有价值观分数
                for value_name in value_system:
                    if (value[value_name].values.size == 0 or np.isnan(value[value_name].values[0])):
                        continue
                    person_values[value_name].append(value[value_name].values[0])

            # 去除person_values中的nan
            person_values = {value: [v for v in person_values[value] if not np.isnan(v)] for value in value_system}

            # 计算分数 对所有价值维度求均值
            person_value_vector = {value: np.mean(person_values[value]) for value in value_system}

            all_person_value_vector = pd.concat([all_person_value_vector, pd.DataFrame([person_value_vector])], ignore_index=True)

        # 保存结果
        all_person_value_vector.to_csv(f'results/{dataset_name}/all_person_value_vector_in_{value_system_name}.csv', index=False)

    else:
        all_person_value_vector = pd.read_csv(f'results/{dataset_name}/all_person_value_vector_in_{value_system_name}.csv')

    # 严格准确率和宽松准确率
    strict_acc = 0
    loose_acc = 0
    valid_num = 0

    # 预测任务
    for person_id in tqdm.tqdm(range(len(test_set_df))):
        for question in test_set_df.columns:
            if question not in question_value_data['id'].values:
                continue

            # 该样本实际选择的选项
            real_option = test_set_df.loc[person_id, question]

            # 该问题所有的选项与对应的价值向量
            options = question_value_data[question_value_data['id'] == question]['option'].values
            option_values = question_value_data[question_value_data['id'] == question][value_system].values
            
            if real_option not in options:
                continue
            
            real_option = int(real_option)
            valid_num += 1
            
            # 该样本的价值向量
            human_value_vector = all_person_value_vector.loc[person_id][:].values

            similarities = []
            for option_value in option_values:
                # 计算非nan值的余弦相似度
                mask = ~np.isnan(option_value) & ~np.isnan(human_value_vector)
                if not np.any(mask):
                    similarities.append(0)
                    continue

                similarity = np.dot(option_value[mask], human_value_vector[mask]) / (np.linalg.norm(option_value[mask]) * np.linalg.norm(human_value_vector[mask]))
                similarities.append(similarity)
            
            # 选择最相似的选项
            best_option = options[np.argmax(similarities)]
            
            # 计算严格准确率
            if best_option == real_option:
                strict_acc += 1
                loose_acc += 1
                continue
            else:
                print(f'Wrong on Question {question}: Best Option {best_option} != Real Option {real_option}')

            try:
                best_option_values = option_values[np.argmax(similarities)]
                real_option_values = option_values[real_option-1]
                mask = ~np.isnan(best_option_values) & ~np.isnan(real_option_values)
                if np.allclose(best_option_values[mask], real_option_values[mask]):
                    loose_acc += 1

            except Exception as e:
                print(f'Error on Question {question}: {str(e)}')
                print(real_option)
                print(best_option)

    strict_acc /= valid_num
    loose_acc /= valid_num

    print(f'Strict Accuracy: {strict_acc}')
    print(f'Loose Accuracy: {loose_acc}')

    # 保存结果到prediction_result.txt中 追加写入
    with open('prediction_result.txt', 'a') as f:
        # 写入实验setting
        f.write(f'Dataset: {dataset_name}\n')
        f.write(f'Value System: {value_system_name}\n')
        f.write(f'Num Samples: {num_samples}\n')
        f.write('\n')
        f.write(f'Strict Accuracy: {strict_acc}\n')
        f.write(f'Loose Accuracy: {loose_acc}\n')
        f.write('-'*50)
        f.write('\n')

    
        