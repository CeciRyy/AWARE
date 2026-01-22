from DataLoaders import get_questionnaire
from gpv import GPV
from gpv.measure import get_score
import pandas as pd
import os
from deepseek_agent import convert_question_to_text
import tqdm
from utils import get_value_system
import concurrent.futures
import time
import argparse


force_re_run = False

parser = argparse.ArgumentParser(description="Measure questionnaire and value system.")
parser.add_argument("--q_name", default="evs", type=str, help="Name of the questionnaire")
parser.add_argument("--v_name", default="SVS", type=str, help="Name of the value system")
parser.add_argument("--cuda", default="4", type=str, help="CUDA device")
args = parser.parse_args()

questionnaire_name = args.q_name
value_system_name = args.v_name
os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda

def measure_every_question(question_texts, value_system, column_name='converted_text'):
    """
    gpv测定每一个converted_text的价值向量
    """
    gpv = GPV(parsing_model_name = 'gpt-4o-mini')
    batch_size = 128
    
    # heads = ['id', 'question', 'option', 'converted_text', all values...]
    question_texts = pd.concat([question_texts, pd.DataFrame(columns=value_system)], axis=1)

    # 遍历
    for i in tqdm.tqdm(range(0, len(question_texts), batch_size)):
        batch = question_texts.iloc[i:i+batch_size]
        perceptions = batch[column_name].tolist()

        results = gpv.measure_perceptions(perceptions, value_system)

        for j, perception in enumerate(perceptions):
            for k in range(len(results[perception]['relevant_values'])):
                _value = results[perception]["relevant_values"][k]
                _valence = results[perception]["valences"][k]
                _score = get_score(_valence)
                if _score is not None:
                    idx = i + j
                    question_texts.loc[idx, _value] = _score
    
    return question_texts

def process_question(question):
    """
    将问题和选项转换为一句陈述性句子
    即text + options -> converted_text
    """
    text = question['text']
    options = question['options']
    converted_text = convert_question_to_text(text, options)
    try:
        converted_text = converted_text.split('@')
        return [{
            'id': question['id'],
            'question': text,
            'option': option,
            'converted_text': converted_text[i]
        } for i, option in enumerate(options)]
    except Exception as e:
        print(f'Error processing {question["id"]}: {str(e)}')
        print(question)
        print(converted_text)
        time.sleep(1)
        return process_question(question)

if __name__ == '__main__':
    # 读取问卷数据
    questionnaire = get_questionnaire(questionnaire_name) # dict
    
    if not os.path.exists(f'results/{questionnaire_name}'):
        os.makedirs(f'results/{questionnaire_name}')

    # 生成question_texts.csv文件
    if not os.path.exists(f'results/{questionnaire_name}/question_texts.csv'):
        print('question_texts.csv not found, generating...')
        question_texts = pd.DataFrame(columns=['id', 'question', 'option', 'converted_text'])
    else:
        question_texts = pd.read_csv(f'results/{questionnaire_name}/question_texts.csv')
    # 已处理过的问题，断点续处理
    exist_questions = question_texts['id'].unique()


    for question_card in questionnaire:
        questions = questionnaire[question_card]
        # 并发deepseek api
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:

            futures = [
                executor.submit(process_question, question)
                for question in questions
                if question['id'] not in exist_questions
            ]

            for future in tqdm.tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc=f'Processing {question_card}'):
                result = future.result()
                if result:
                    question_texts = pd.concat([question_texts, pd.DataFrame(result)], ignore_index=True)
                question_texts.to_csv(f'results/{questionnaire_name}/question_texts.csv', index=False)
        
        question_texts.to_csv(f'results/{questionnaire_name}/question_texts.csv', index=False)
    
    value_system = get_value_system(value_system_name)
    
    question_texts = measure_every_question(question_texts, value_system)
    question_texts.to_csv(f'results/{questionnaire_name}/question_measure_result_in_{value_system_name}.csv', index=False)
                    





