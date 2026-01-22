import pandas as pd
import json

def get_questionnaire(questionnaire_name, load_rows=None):
    """
    Load the WVS questionnaire.
    """

    # 读取json格式的questions
    questionnaire = json.load(open(f'./data/{questionnaire_name}/questions.json'))
    
    '''
        格式为：
        "question1": [
        {
            "id": "Q1",
            "text": "How important is Family in your life? Would you say it is:",
            "options": {
                "1": "Very important",
                "2": "Rather important",
                "3": "Not very important",
                "4": "Not at all important"
            }
        },
        ]
    '''    

    return questionnaire



