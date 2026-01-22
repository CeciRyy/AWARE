# Analysis Pipeline: PCA & EFA

This directory contains the Python scripts used to perform dimensionality reduction and factor analysis on the processed textual data.

## 🛠️ Script Descriptions

### 1. `1_data_json2csv.py`
Converts raw JSON data into a flattened CSV format suitable for matrix-based statistical analysis.

### 2. `2_PCA.py`
Performs **Principal Component Analysis** to reduce the dimensionality of the feature space. This script outputs:
- Explained variance ratios.
- Scree plots for determining the number of components.
- Principal component loadings.

### 3. `3_EFA.py`
Executes **Exploratory Factor Analysis** to identify the underlying latent structure of the political/blogging dimensions. It utilizes rotation methods to improve interpretability.

### 4. `4_PCA_factor_corr.py`
Calculates the correlation matrix between the identified factors/components to validate the independence or relationship between different thematic dimensions.

---
**Note**: Ensure that `1_data_json2csv.py` is executed first to generate the necessary CSV inputs for the subsequent statistical scripts.


## Code Structure

```
pca/                        # Statistical analysis pipeline
├── dataset/                # Dataset samples
│── 1_data_json2csv.py      # Data format conversion script
│── 2_PCA.py                # Principal Component Analysis
│── 3_EFA.py                # Exploratory Factor Analysis
│── 4_PCA_factor_corr.py    # Factor correlation analysis
│── README.md               # Analysis documentation
```

