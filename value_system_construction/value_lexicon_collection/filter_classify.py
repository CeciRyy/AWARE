import json
import sys
import os
import numpy as np
from tqdm import tqdm
from itertools import combinations
import warnings
import json
import models_substrate.models_substrate as subLLM


def process_jsonl(input_jsonl_file):
    formatted_strings = []  # List to store the final formatted strings

    with open(input_jsonl_file, 'r', encoding='utf-8') as in_f:
        # Iterate through each line in the JSONL file
        for line in in_f:
            # Parse the JSON line
            data = json.loads(line.strip())

            # Extract the value and explanations
            value = data.get("value", "")
            # explanations = data.get("explanation", [])
            explanation = data.get("explanation", "")

            # Format the explanations in the desired format
            # explanation_str = ' '.join([f"explanation {i + 1}: {explanation}\n" for i, explanation in enumerate(explanations)]) # reclassify
            explanation_str = explanation # refilter

            # Format the final string and append to the list
            formatted_strings.append(f"value term: {value}\nvalue explanation: {explanation_str}")

    return formatted_strings

model_name = "gpt-4o-mini"
system_prompt_reclassify = """[Background]
You are an expert in Psychology and personal values. 
- A value is a relatively enduring characteristic of individuals that reflects what is important to them and that guides them in their behaviours and their decisions.
- A value should transcend specific situations and be personally and socially preferable. No specific ideologies (e.g. Communism) or religious convictions (e.g. Christianity) are included. While unity and religion are both considered as human values.
Given a word or a phrase with its explanations, you need to decide whether it is a possible human value or there is a better way to express it. 

[Task]
- If the word/phrase is not a human value, refine it according to the explanations. If the explanations don't describe a value, return "no."
- If the explanations are consistent, summarize them into a single explanation (≤15 words).
- If the explanations reflect significantly different values, split and summarize each value with a corresponding explanation (≤15 words). Give no more than 5 split values for one given word/phrase. 
- Output the values with each explanation wrapped in a list.

---
[Example for refined values]
response format: [{"value" : "power", "explanation": "Desire for influence, authority, and the ability to command resources or people."}]
---
[Example for split values]
response format: [{"value" : "achievement", "explanation": "Personal success through demonstrating competence according to social standards."}, {"value" : "hedonism", "explanation": "pleasure or sensuous gratification for oneself."}]
---
[Example for item that is not a human value]
response format: [{"value" : "None", "explanation" : "None"}]
"""

system_prompt_refilter = """[Background]
You are an expert in Psychology and personal values. 
- A human value is a relatively enduring characteristic of individuals that reflects what is important to them and that guides them in their behaviours and their decisions.
- A human value should transcend specific situations and be personally and socially preferable. 
    - No specific ideologies (e.g. Communism) or religious convictions (e.g. Christianity) are included. While Unity and Religion are both considered as human values.
    - No specific social issues (e.g. energy diversity) are included. While Sustainability and Resilience are both considered as human values.
Given a word or a phrase with its explanation, you need to decide whether it is a possible human value or there is a better way to express it. 

[Task]
- If the explanation describes a human value, return.
- If the explanation describes a human value but the term isn't a human value, refine the term to a most relevant human value.
- If the explanation doesn't describe a value, return "None."

---
[Example for output value]
response format: [{"value" : "power", "explanation": "Desire for influence, authority, and the ability to command resources or people."}]
---
[Example for item that is not a human value]
response format: [{"value" : "None", "explanation" : "None"}]
"""


user_prompt_reclassify = "Refine, split or deny the given description for a human value:\n{value}"
user_prompt_refilter = "Refine or deny the given value:\n{value}"

# model = subLLM.SubstrateLLMModel(model_name, system_prompt=system_prompt_reclassify)
model = subLLM.SubstrateLLMModel(model_name, system_prompt=system_prompt_refilter)

path = "your/input/path.jsonl"
values = process_jsonl(path)

# with open(path, "r") as f:
#     value2priority = json.load(f)
#
# print(list(value2priority.items())[:10])

# Sort values by priority
# values = sorted(value2priority.keys(), key=lambda x: value2priority[x], reverse=True)
# print(values[:10])
#
results = []
#
values_filtered = []

# user_prompts = [user_prompt_reclassify.format(value=value) for value in values]
user_prompts = [user_prompt_refilter.format(value=value) for value in values]

batch_size = 50
for i in tqdm(range(0, len(values), batch_size)):
    batch = values[i:i+batch_size]
    responses = model(user_prompts[i:i+batch_size], response_format="json")
    for response in responses:
        try:
            response_loaded = json.loads(response.strip("```json").strip("```"))
            extracted_data = [{"value": item["value"], "explanation": item["explanation"]} for item in response_loaded]
            results.append(extracted_data)
        except Exception as e:
            print(e)
            warnings.warn(f"Failed to extract the perception: {response}")
            values = []

# Save filtered values
path = "your/output/path.json"
print(len(results))
with open(path, "w") as f2:
    json.dump(results, f2)

