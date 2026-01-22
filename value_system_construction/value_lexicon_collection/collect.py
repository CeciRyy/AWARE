from ValueExtractor import ValueExtractor
import json
import glob
import os
from collections import defaultdict

def collect_value_contextual(perceptions, save_path):
    system = ValueExtractor(model_name="gpt-4o-mini", temperature=0.)
    contextual_values = system.extract(perceptions)

    value_dict = defaultdict(lambda: {'freq': 0, 'explanation': []})

    for item in contextual_values:
        value = item['value']
        explanation = item['explanation']
        value_dict[value]['freq'] += 1
        value_dict[value]['explanation'].append(explanation)

    output = []
    for value, info in value_dict.items():
        output.append({
            "value": value,
            "freq": info['freq'],
            "explanation": info['explanation']
        })

    with open(save_path, 'w', encoding='utf-8') as f:
        for entry in output:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n') 


if __name__ == '__main__':

    pattern = './dataset/parsing_results_sample.txt'
    matching_paths = glob.glob(pattern)

    for path in matching_paths:

        save_path = path.replace(".txt", "_base.jsonl")
        # If already parsed, skip
        if os.path.exists(save_path):
            print(f"Already parsed: {path}")
            continue

        with open(path, "r", encoding="utf8") as f:
            perceptions = f.readlines()

        collect_value_contextual(perceptions, save_path)

