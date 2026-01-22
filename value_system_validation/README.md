# Questionnaire Measurement and Human Evaluation

This directory contains the scripts required to replicate the questionnaire mapping and human value evaluation pipeline.

## Directory Setup
Ensure the `data/` folder is placed in the project root directory, at the same level as this `README.md` file.

---

## 🚀 Step-by-Step Instructions

### 1. Questionnaire Measurement
First, execute the `measure_questionnaire.py` script. This process maps questionnaire items to the specified value system and generates the following files:
- `question_texts.csv`
- `question_measure_result_in_[v_name].csv`

**Parameters:**
* `--q_name`: The name of the questionnaire (e.g., `wvs`).
* `--v_name`: The name of the value system (e.g., `SVS`).
* `--cuda`: The index of the GPU to be utilized (e.g., `0`).

```shell
python ./measure_questionnaire.py --q_name wvs --v_name SVS --cuda 0
```

### 2. Human Value Evaluation
Next, execute the evaluate_human.py script. This generates the all_person_value_vector_in_\[v_name\].csv file and outputs the final prediction accuracy results to the console.

**Parameters:**

* `--q_name`: The name of the questionnaire.
* `--v_name`: The name of the value system.
* `num_samples`: The total number of samples to be processed (e.g., 500).

```shell
python ./evaluate_human.py --q_name "$q_name" --v_name "$v_name" --num_samples 500
```