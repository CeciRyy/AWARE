import os
from pprint import pprint
import json
import glob
import pandas as pd
from collections import defaultdict

from gpv.gpv.parser import Parser, EntityParser
from gpv.gpv import GPV

parsing_model_name = "gpt-4o-mini"

# parser = Parser(model_name=parsing_model_name)
gpv = GPV(parsing_model_name=parsing_model_name)

def parse_text_by_file(path):

    log_save_path = path.replace("split_data", "parsed")
    save_dir = os.path.dirname(log_save_path) + "/log"

    # If already parsed, skip
    if os.path.exists(log_save_path):
        print(f"Already parsed: {path}")
        return

   # Open the input file and load data into a DataFrame
    with open(path, 'r', encoding='utf-8') as f1:

        # Load CSV and extract the 'text' column into a list
        df = pd.read_csv(path)
        responses = df['text'].tolist()

    # Determine the number of chunks required for batch processing (2000 items per batch)
    batch_size = 2000
    num_chunks = len(responses) // batch_size + (1 if len(responses) % batch_size != 0 else 0)

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    print(f"input {len(responses)} blogs in total")

    # Segment data by batch_size and process sequentially
    for i in range(num_chunks):
        # Calculate start and end indices for the current batch
        start_idx = i * batch_size

        end_idx = min((i + 1) * batch_size, len(responses))  # Ensure the end index does not exceed the total length of the data

        # Retrieve the subset of data for the current batch
        current_responses = responses[start_idx:end_idx]

        print(f"input {len(current_responses)} blogs this round")

        # Process the current batch using the GPV parser
        # This invokes the gpv.parse_texts function for thematic/perception parsing
        parsing_results = gpv.parse_texts(current_responses)  

        log_save_path = os.path.join(save_dir, os.path.splitext(os.path.basename(path))[
            0] + f"_perception_parsing_results_{i + 1}.txt")

        with open(log_save_path, 'w', encoding='utf-8') as f2:
            for lines in parsing_results:
                if lines:
                    for line in lines:
                        f2.write(line + '\n')

def parse_text_by_id(path):

    save_dir = os.path.dirname(path.replace("split_data", "parsed"))


    id_text_dict = {}

    # Open the file and read the lines into a list
    with open(path, 'r', encoding='utf-8') as f1:
        # responses = f1.readlines()
        # responses =  [line.strip() for line in responses]
        df = pd.read_csv(path)


        for index, row in df.iterrows():
            id_value = row['id']
            text_value = row['text']

            if id_value in id_text_dict:
                id_text_dict[id_value].append(text_value)
            else:
                id_text_dict[id_value] = [text_value]

        for id_value, text_list in id_text_dict.items():

            log_save_path = os.path.join(save_dir, os.path.splitext(os.path.basename(path))[0] + f"_perception_parsing_results_{id_value}.jsonl")

            # If already parsed, skip
            if os.path.exists(log_save_path):
                print(f"Already parsed: {log_save_path}")
                continue

            responses = text_list
            print(f"input {len(responses)} blogs for id {id_value}")

            parsing_results = gpv.parse_texts(responses)
            with open(log_save_path, 'w', encoding='utf-8') as f:
                for index, lines in enumerate(parsing_results):
                    if lines:
                        for line in lines:
                            # print({"id": id_value,"text": index,"perception": line})
                            f.write(json.dumps({"id": id_value,"text": index,"perception": line}) + '\n')  # 每行一个 JSON 对象


if __name__ == '__main__':

    pattern = './dataset/split_data/sample.csv'
    matching_paths = glob.glob(pattern)

    for path in matching_paths:
        # parse_text_by_file(path)
        parse_text_by_id(path)



