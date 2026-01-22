import numpy as np
import pandas as pd
import os
import json
import ast
from tqdm import tqdm

def get_value_system(name='SVS'):
    try:
        values = []
        with open(f'data/ValueSystems/{name}.txt', 'r') as f:
            for line in f:
                values.append(line.strip())
    except:
        raise NotImplementedError
    
    return values

def get_human_data(name='wvs_small', test_rate=0.2, num_samples=None):
    if name == 'wvs':
        if num_samples:
            human_data_df = pd.read_csv('data/wvs/wvs_data.csv', nrows=num_samples)
        else:
            human_data_df = pd.read_csv('data/wvs/wvs_data.csv')
        human_data_df = human_data_df.iloc[:, 40:335]

        test_columns = human_data_df.sample(frac=test_rate, axis=1).columns
        train_columns = human_data_df.columns.difference(test_columns)
        
        train_df = human_data_df[train_columns]
        test_df = human_data_df[test_columns]
        
        return train_df, test_df
    
    elif name=='wvs_small':
        if num_samples:
            human_data_df = pd.read_csv('data/wvs/wvs_data_small.csv', nrows=num_samples)
        else:
            human_data_df = pd.read_csv('data/wvs/wvs_data_small.csv')
        human_data_df = human_data_df.iloc[:, 40:335]

        test_columns = human_data_df.sample(frac=test_rate, axis=1).columns
        train_columns = human_data_df.columns.difference(test_columns)
        
        train_df = human_data_df[train_columns]
        test_df = human_data_df[test_columns]
        
        return train_df, test_df

    elif name=='evs':
        if num_samples:
            human_data_df = pd.read_csv('data/evs/evs_data.csv', nrows=num_samples)
        else:
            human_data_df = pd.read_csv('data/evs/evs_data.csv')
        human_data_df = human_data_df.loc[:, [col for col in human_data_df.columns if col.startswith('v') and '_' not in col]]


        test_columns = human_data_df.sample(frac=test_rate, axis=1).columns
        train_columns = human_data_df.columns.difference(test_columns)
        
        train_df = human_data_df[train_columns]
        test_df = human_data_df[test_columns]
        
        return train_df, test_df

    elif name=='evs_small':
        if num_samples:
            human_data_df = pd.read_csv('data/evs/evs_data_small.csv', nrows=num_samples)
        else:
            human_data_df = pd.read_csv('data/evs/evs_data_small.csv')
        # human_data_df = human_data_df.iloc[:, 21:308]
        # 选出所有v开头且没有下划线的列
        human_data_df = human_data_df.loc[:, [col for col in human_data_df.columns if col.startswith('v') and '_' not in col]]

        test_columns = human_data_df.sample(frac=test_rate, axis=1).columns
        train_columns = human_data_df.columns.difference(test_columns)
        
        train_df = human_data_df[train_columns]
        test_df = human_data_df[test_columns]
        
        return train_df, test_df

    elif name=='cgss':
        if num_samples:
            human_data_df = pd.read_csv('data/cgss/cgss_data.csv', nrows=num_samples)
        else:
            human_data_df = pd.read_csv('data/cgss/cgss_data.csv')
        human_data_df = human_data_df.iloc[:, 88:694]

        test_columns = human_data_df.sample(frac=test_rate, axis=1).columns
        train_columns = human_data_df.columns.difference(test_columns)
        
        train_df = human_data_df[train_columns]
        test_df = human_data_df[test_columns]
        
        return train_df, test_df
    
    elif name=='cgss_small':
        if num_samples:
            human_data_df = pd.read_csv('data/cgss/cgss_data_small.csv', nrows=num_samples)
        else:
            human_data_df = pd.read_csv('data/cgss/cgss_data_small.csv')
        human_data_df = human_data_df.iloc[:, 88:694]

        test_columns = human_data_df.sample(frac=test_rate, axis=1).columns
        train_columns = human_data_df.columns.difference(test_columns)
        
        train_df = human_data_df[train_columns]
        test_df = human_data_df[test_columns]
        
        return train_df, test_df

    else:
        print(f'Error: {name} not found')
        raise NotImplementedError
    
def get_question_value_data(name='wvs', value_system_name='SVS'):
    # if name == 'wvs' and value_system_name == 'svs':
    #     question_value_df = pd.read_csv('results/wvs/question_measure_value_result_in_svs.csv')
    #     return question_value_df
    # else:
    #     raise NotImplementedError
    try:
        if name.endswith('small'):
            name = name[:-6]
            # print(value_system_name)
        question_value_df = pd.read_csv(f'results/{name}/question_measure_result_in_{value_system_name}.csv', dtype={'option': int})
        return question_value_df
    except:
        raise NotImplementedError

if __name__ == '__main__':
    # wvs = pd.read_csv('data/wvs/wvs_data.csv')

    # wvs = wvs[:10]

    # wvs.to_csv('data/wvs/wvs_data_small.csv', index=False)
    data = get_human_data(name='evs_small', test_rate=0.2)
    print(data[0].columns)
