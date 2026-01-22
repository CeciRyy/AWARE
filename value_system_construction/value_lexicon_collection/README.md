# Lexicon Collection

Step 1: Compile datasets including value-laden expressions. The involved datasets include sampled Manifesto Project Dataset and Blog Authorship Corpus. We provide `\dataset\parsing_results_sample.txt` to give an example.

Step 2: Identify the value lexicons reflected in the datasets using LLM. The code can be found in `ValueExtractor.py` and `collect.py`.


# Filtering

- `filter_classify.py`:   Here, we filter the non-value lexicons with LLM. Prompts can be found in the code.
- `filter_dedup.py`:   Here, we filter the duplicate lexicons using ROUGE and embeddings.