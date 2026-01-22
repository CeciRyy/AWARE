import pandas as pd
from gpv import GPV
from gpv.measure import get_score
import tqdm
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import logging

# 设置日志配置
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('valid_inventory.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)
gpv = GPV(parsing_model_name = 'gpt-4o-mini')

def measure_every_question(gpv, perceptions, value_system):
    """
    gpv测定每一个perception的价值向量
    """
    batch_size = 256
    
    return_results = pd.DataFrame(columns=['perception'] + value_system)

    # 遍历
    for i in tqdm.tqdm(range(0, len(perceptions), batch_size), desc='分batch测定'):
        batch = perceptions[i:i+batch_size]

        results = gpv.measure_perceptions(batch, value_system)

        for j, perception in enumerate(batch):
            idx = i + j
            # 设置perception列
            return_results.loc[idx, 'perception'] = perception
            
            for k in range(len(results[perception]['relevant_values'])):
                _value = results[perception]["relevant_values"][k]
                _valence = results[perception]["valences"][k]
                _score = get_score(_valence)
                if _score is not None:
                    return_results.loc[idx, _value] = _score
    
    return return_results

# 遍历问卷
# 遍历 .data/ 目录下的所有文件
inventory_names = []
with open('./data/ValueSystems/value_system_names.txt') as f:
    for line in f:
        inventory_names.append(line.strip())

# inventory_names = inventory_names[inventory_names.index('NFCC1993'):]
# inventory_names = ['CAT-PD']

# 收集 value dimensions
value_system_dimensions = {}
for inventory_name in inventory_names:
    with open(f'./data/ValueSystems/{inventory_name}.txt') as f:
        value_system_dimensions[inventory_name] = []
        for line in f:
            # value_system_dimensions[inventory_name].append(''.join(filter(str.isalpha, line.strip().lower())))
            value_system_dimensions[inventory_name].append(line.strip())

# 收集 items 和 groundtruth
value_system_items = {}
value_system_groundtruth = {}
value_system_orientation = {}
all_items = pd.read_csv('./data/validation_task/value_orientation.csv')
for inventory_name in inventory_names:
    value_system_items[inventory_name] = all_items[all_items['questionnaire info'] == inventory_name]['scenario description'].tolist()
    value_system_groundtruth[inventory_name] = all_items[all_items['questionnaire info'] == inventory_name]['corresponding value'].tolist()
    value_system_orientation[inventory_name] = all_items[all_items['questionnaire info'] == inventory_name]['Agreement'].fillna(0).astype(int).tolist()

for inventory_name in tqdm.tqdm(inventory_names, desc='测定问卷'):
    # 测定每一个perception的价值向量
    perceptions = value_system_items[inventory_name]

    if len(perceptions) == 0:
        logger.info(f"问卷 {inventory_name} 没有perception")
        continue
    
    value_system = value_system_dimensions[inventory_name]
    logger.info(f"测定问卷 {inventory_name}: {value_system}")
    results = measure_every_question(gpv, perceptions, value_system)
    results.columns = ['perception'] + [''.join(filter(str.isalpha, col.lower())) for col in results.columns[1:]]
    
    # 检查perception顺序是否正确
    assert results['perception'].tolist() == perceptions

    correct_count = 0
    for i in range(len(perceptions)):
        gt = ''.join(filter(str.isalpha, value_system_groundtruth[inventory_name][i].lower()))

        if gt not in results.columns:
            logger.info(f"维度 {gt} 不存在")
            logger.info(f"results.columns: {results.columns}")
            continue
        
        # 以下是原版实验的判断方式
        # 但是其实有问题 因为结果中gt对输出可能是NaN，即gpv未检出gt维度
        # 在原版实现中将这种情况视为正确
        # if value_system_orientation[inventory_name][i] == 1 and results.iloc[i][gt] < 0:
        #     continue
        # elif value_system_orientation[inventory_name][i] == -1 and results.iloc[i][gt] > 0:
        #     continue
        # elif results.iloc[i][gt] == 0:
        #     continue
        # else:
        #     correct_count += 1
        
        # 下面是理论上更正确的判断方式
        if results.iloc[i][gt] > 0 and value_system_orientation[inventory_name][i] == 1:
            correct_count += 1
        elif results.iloc[i][gt] < 0 and value_system_orientation[inventory_name][i] == -1:
            correct_count += 1
        elif value_system_orientation[inventory_name][i] == 0:
            correct_count += 1
    logger.info(f"问卷 {inventory_name} 的正确率: {correct_count / len(perceptions)}: {correct_count}/{len(perceptions)}")

    
    
   

