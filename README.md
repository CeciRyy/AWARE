# Environment Setup and Dependencies

This guide outlines the steps required to configure the Python environment for replicating the study. Due to privacy and security policies, all API keys and internal service endpoints have been redacted and must be provided by the user.
This file is only used to inform the overall installation and configuration. Details of different modules should be found in the `README.md` file in the corresponding folder.

## 1. Prerequisites

- **Python**: Version 3.8 or higher.
- **Virtual Environment**: It is highly recommended to use a virtual environment.

```bash
# Create a virtual environment
python -m venv venv

# Activate the environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

## 2. Installation

Install the required third-party libraries using `pip`:

```bash
pip install -r requirements.txt
```

### Dependency Breakdown
* **Authentication**: `msal` for Substrate LLM access.
* **LLMs & NLP**: `openai`, `transformers`, `torch`, and `rouge_score`.
* **Statistical Analysis**: `factor_analyzer` (PCA/EFA), `pingouin`, and `scikit-learn`.
* **Data Handling**: `pandas`, `numpy`.
* **Visualization**: `matplotlib`.

## 3. API Configuration

The scripts rely on two primary external services. You must set up your own credentials to run the inference pipelines.

### A. DeepSeek / OpenAI API
The system uses an OpenAI-compatible interface to call the DeepSeek model.
- **Variable Name**: `DEEPSEEK_API_KEY`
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
- **Setup**: Update the placeholders within the `LLMClient` and `LLMEmbedClient` class as instructed in the source code when needed.
