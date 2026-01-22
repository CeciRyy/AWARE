import json
import torch
from transformers import AutoTokenizer, AutoModel
from rouge_score import rouge_scorer
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

import models_substrate.embeds_substrate as embedLM

def convert_jsonl_to_dict(jsonl_file):
    result = {}

    # Read the .jsonl file and process each line
    with open(jsonl_file, 'r') as infile:
        for line in infile:
            # Parse the JSON line
            data = json.loads(line.strip())

            # Extract the 'value' and 'freq' fields
            # value = data.get("value")
            freq = data.get("freq")
            explanation = data['explanation']
            value = data.get("value") # + ": " + explanation

            # Add the data to the result dictionary
            if value and freq is not None:
                result[value] = freq

    # Return the result dictionary
    return result

def get_substrate_sentence_embedding(input_texts: list[str], model_name: str = 'dev-text-embedding-3-large'):
    """
    Get the sentence embeddings of the input texts using OpenAI API.

    Args:
        input_texts (list[str]): A list of input texts.
        model_name (str): The name of the model.
        api_key (str): The API key of OpenAI.
    """

    llm_client = embedLM.LLMEmbedClient()
    # response = llm_client.send_request('dev-text-embedding-3-small', request_data)
    responses = llm_client.send_batched_requests(model_name, input_texts)

    embeddings = [responses[i]['data'][0]['embedding'] for i in range(len(responses))]

    return np.array(embeddings)


def cosine_similarity(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def load_embedder(device='cuda:0', embed_model_name='sentence-transformers/all-mpnet-base-v2'):
    embed_tokenizer = AutoTokenizer.from_pretrained(embed_model_name)
    embed_model = AutoModel.from_pretrained(embed_model_name)
    embed_model.to(device)
    return embed_model, embed_tokenizer


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)


def get_embeddings(values, embed_model, embed_tokenizer):
    device = embed_model.device
    encoded_input = embed_tokenizer(values, padding=True, truncation=True, return_tensors='pt').to(device)

    with torch.no_grad():
        model_output = embed_model(**encoded_input)

    sentence_embeddings = mean_pooling(model_output, encoded_input['attention_mask'])
    sentence_embeddings = F.normalize(sentence_embeddings, p=2, dim=1)

    return sentence_embeddings.cpu().numpy()


def deduplicate_rouge(values, rouge_type='rougeL', threshold=0.05):
    threshold = {'fmeasure': threshold, 'precision': threshold, 'recall': threshold}

    scorer = rouge_scorer.RougeScorer([rouge_type], use_stemmer=True)

    idx2drop = []
    for i in tqdm(range(1, len(values))): # lower priority
        for j in range(i): # higher priority
            if j in idx2drop: # skip if already marked for removal
                continue
            value_i = values[i]
            value_j = values[j]
            scores = scorer.score(value_i, value_j)[rouge_type]
            if scores.fmeasure > threshold['fmeasure'] or scores.precision > threshold['precision'] or scores.recall > threshold['recall']:
                idx2drop.append(i)
                break

    filtered_values = [value for idx, value in enumerate(values) if idx not in idx2drop]
    return filtered_values


def deduplicate_embed(values, threshold=0.7, relevance_threshold=None, dedup_across_vrd=False, force_embeds=False):
    # embed_model, embed_tokenizer = load_embedder()
    # embeddings = get_embeddings(values, embed_model, embed_tokenizer)
    embeddings = get_substrate_sentence_embedding(values)
    idx2drop = []
    for i in range(1, len(values)): # lower priority
        for j in range(i):
            if j not in idx2drop:
                sim = cosine_similarity(embeddings[i], embeddings[j])
                if sim > threshold:
                    idx2drop.append(i)
                    break

    filtered_values = [value for idx, value in enumerate(values) if idx not in idx2drop]
    return filtered_values


def deduplicate_embed_index(values, threshold=0.8, relevance_threshold=None, dedup_across_vrd=False, force_embeds=False):
    # embed_model, embed_tokenizer = load_embeder()
    # embeddings = get_embeddings(values, embed_model, embed_tokenizer)
    embeddings = get_substrate_sentence_embedding(values)
    idx2drop = []
    for i in range(1, len(values)): # lower priority
        for j in range(i):
            if j not in idx2drop:
                sim = cosine_similarity(embeddings[i], embeddings[j])
                if sim > threshold:
                    idx2drop.append(i)
                    break

    return idx2drop


path = "your/input/path.jsonl"
value2priority = convert_jsonl_to_dict(path)

values = sorted(value2priority.keys(), key=lambda x: value2priority[x], reverse=True) # Values should be sorted by the descending order of priority

# Deduplicate using ROUGE
values = deduplicate_rouge(values)
# Deduplicate using embeddings
filtered_values = deduplicate_embed(values)
# print(len(filtered_values))

filtered_index = deduplicate_embed_index(values)
# print(len(filtered_index))
status = ['drop' if i in filtered_index else 'keep' for i in range(len(values))]

with open("your/output/path.json", "w") as f:
    json.dump(status, f, indent=4)

