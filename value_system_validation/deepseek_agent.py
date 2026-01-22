from openai import OpenAI
import os
import time

API_KEY = os.getenv("DEEPSEEK_API_KEY")

client = OpenAI(api_key = API_KEY, base_url="https://api.deepseek.com")

def convert_question_to_text(question, options):
    '''
    Convert the question and options to a list of text

    Argumetns:
    question: str, the question text
    options: list, the options of the question

    Returns:
    list, the text of the question and options
    '''

    prompt = '''
        接下来将提供给你一个心理学问卷的问题，以及对应的多个选项。请你将问题和选项转换为一个陈述性的句子。

        你需要输出多个句子，每个选项对应一个句子。

        直接输出句子即可，不需要给出序号或者其他额外信息。

        使用@符号来分隔不同的句子。

        你需要根据你对于问题和选项的理解将其转换为**尽可能通顺、有逻辑**的句子。选项中的原始表述可能是符合量表的风格，但是不符合日常表达的风格，你需要对其进行转换。

        如果遇到打分题，你不需要将分数转换为表示程度的词，可以直接用类似“如果用1-10分来评价，我认为我xxxxxxx的程度是y分”这样的句子来表示。

        所有的输出都应该是**英文**的。
    '''

    question_and_options = f'''
        问题：{question}
        选项：{options}
    '''

    try:
        response = client.chat.completions.create(
            model = 'deepseek-chat',
            messages = [
                {
                    "role": "system",
                    "content": prompt
                },
                {
                    "role": "user",
                    "content": question_and_options
                }
            ]
        )
        content = response.choices[0].message.content
    except Exception as e:
        print(f'Agent: Error processing {question}: {str(e)}')
        print('Retrying...')
        # 重试直至成功
        time.sleep(1)
        return convert_question_to_text(question, options)

    return content


if __name__ == '__main__':
    question = "你认为自己是一个有创造力的人吗？"
    options = ["非常不同意", "不同意", "中立", "同意", "非常同意"]
    sentence = convert_question_to_text(question, options)
    print(sentence)
