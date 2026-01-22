import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import json
import glob
from tqdm import tqdm

from gpv.gpv import GPV
from gpv.gpv.measure import get_score
import torch

gpv = GPV(device='cuda:0')

value_path = "./dataset/value-sample.json"
with open(value_path, "r") as f:
    values2freq = json.load(f)
values = list(values2freq.keys())

pattern = "./dataset/parsed/*_parsing_results_*.jsonl"

subject_paths = glob.glob(pattern)


for subject in subject_paths[:5]:

    save_path = subject.replace(".jsonl", "_measurement_results.json").replace("byID", "measureID")
    save_path2 = subject.replace(".jsonl", "_measurement_results_all.json").replace("byID", "measureID")
    if os.path.exists(save_path):
        print(f"Already measured: {subject}")
        continue

    print(f"Measuring: {subject}")

    # with open(subject, "r") as f:
    #     data = json.load(f)
    # perceptions = []
    # qa_pairs = data["qa_pairs"]
    # for qa_pair in qa_pairs:
    #     parsing_results = qa_pair["parsing_results"]
    #     perceptions.extend(parsing_results)

    perceptions = []

    # Open the JSONL file and read line by line
    with open(subject, 'r') as file:
        for line in file:
            # Parse each line as a JSON object
            data = json.loads(line)
            # Extract the "perception" field and append to the list
            perceptions.append(data['perception'])


    batch_size = 5

    agg = {value: [] for value in values}

    for i in tqdm(range(0, len(perceptions), batch_size)):
        batch_perceptions = perceptions[i:i+batch_size]
        results = gpv.measure_perceptions(batch_perceptions, values)

        # Aggregate the results
        for perception in batch_perceptions: # iterate over the perceptions of the chunk
            for k in range(len(results[perception]["relevant_values"])): # iterate over the relevant values of the perception
                _value = results[perception]["relevant_values"][k]
                _valence = results[perception]["valences"][k]
                _score = get_score(_valence)
                if _score is not None:
                    agg[_value].append(_score)
    
    # Save the results
    with open(save_path2, "w") as f:
        json.dump(agg, f, indent=4)

    for value in values:
        if len(agg[value]) > 0:
            agg[value] = sum(agg[value]) / len(agg[value])
        else:
            agg[value] = None

    with open(save_path, "w") as f:
        json.dump(agg, f, indent=4)
