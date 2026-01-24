# Value System Construction and Survey-based Validation

This repository contains the official implementation for the paper "Exploring Universal Human Values with Large Language Models: The AWARE-Value Model". The project focuses on constructing a multi-dimensional value system based on corpus statistical features and validating it using survey-based empirical data.

## 1. Repository Structure

The project is organized into three primary modules, reflecting the research pipeline:

- `value_system_construction/value_lexicon_collection/`: **Extraction & Lexicon Building.** Focuses on extracting value descriptors from raw text using LLMs and NLP techniques.

- `value_system_construction/value_system_construction/`: **Systemic Construction.** Contains scripts for computing corpus-based statistical features and performing Principal Component Analysis (PCA) or EFA to establish

- `value_system_validation/`: **Empirical Validation.** Validates the constructed value system using survey dataset results through psychometric and statistical testing. 

[!IMPORTANT] Note on Human Subject Data: While this repository provides the code for statistical validation of online data, the raw data related to human participant experiments are not included in this GitHub repository. The validation results via human participants can be found in the paper.


## 2. Environment Setup

This section outlines the steps required to configure the Python environment for replicating the study. Due to privacy and security policies, all API keys and external service endpoints have been redacted and must be provided by the user.
This file is only used to inform the overall installation and configuration. Details of different modules should be found in the `README.md` file in the corresponding folder.

## 2.1 Prerequisites

- **Python**: Version 3.8 or higher.
- **Virtual Environment**: You can use either `venv` or `conda` to manage your environment.

### Option A: Using venv

```bash
# Create a virtual environment
python -m venv venv

# Activate the environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### Option B: Using Conda

```bash
# Create a conda environment
conda create -n value_env python=3.8

# Activate the environment
conda activate value_env
```


## 2.2 Installation

Once your environment is active, install the necessary libraries:

```bash
pip install -r requirements.txt
```

### Key Dependencies:

- **Authentication**: `msal` for Substrate LLM access.
- **LLMs & NLP**: `openai`, `transformers`, `torch`, and `rouge_score`.
- **Statistical Analysis**: `factor_analyzer` (PCA/EFA), `pingouin`, and `scikit-learn`.
- **Data Handling**: `pandas`, `numpy`.
- **Visualization**: `matplotlib`.

## 3. API Configuration

The pipeline requires access to external LLM services. Users must provide their own credentials.

### A. DeepSeek / OpenAI API
The system uses an OpenAI-compatible interface to call the DeepSeek model.
- **Variable**: `DEEPSEEK_API_KEY`
- **Configuration**: Set this as an environment variable in your terminal session.

```bash
# macOS / Linux
export DEEPSEEK_API_KEY='your_actual_key_here'

# Windows (Command Prompt)
set DEEPSEEK_API_KEY=your_actual_key_here
```

### B. Microsoft Substrate LLM Service
For the `LLMClient` and `LLMEmbedClient` modules:
- **Service Access**: Provide your own Microsoft Azure `Client ID`, `Tenant ID`, and the `Service Endpoint`.
- **Setup**: These credentials must be manually configured within the source code. Update the placeholders within the `LLMClient` and `LLMEmbedClient` class as instructed in the source code when needed.


## 4. Usage \& Data


### 4.1 Data Availability

Due to the large size of the original datasets exceeding GitHub's file size limits, the full data is not hosted directly in this repository.

- Full Dataset: Follow the instructions in `\value_system_construction\data\` to download the complete corpus.

- Sample Data: We have provided subset samples in the repository for reference.

### 4.2 Running the Pipeline

Detailed instructions for each stage can be found in the `README.md` files located within their respective folders:

1. Start with `value_system_construction/value_lexicon_collection/`: to generate the initial lexicon.

2. Proceed to `value_system_construction/value_system_construction/` to build the dimensions.

3. Finalize with `value_system_validation/` to run the validation scripts.

[!TIP] Performance Note: The total execution time of the pipeline is highly dependent on the volume of the dataset, the concurrency limits of your chosen LLM API service, and the computational resources available for processing high-dimensional embeddings.