
# Data Description: Manifesto Corpus

The **Manifesto Corpus** provides machine-readable texts of electoral programmes unitized into "quasi-sentences". Each unit is annotated with thematic codes representing policy priorities.

## Dataset Specifications (Version 2025-1)
* **Source:** [Manifesto Project (WZB Berlin Social Science Center)](https://manifesto-project.wzb.eu/)
* **Format:** UTF-8 encoded `.csv`
* **Core Variables:**
    * `text`: The original quasi-sentence from the manifesto.
    * `text_en`: Machine-translated English text (where available).
    * `cmp_code`: The 3-digit Manifesto Project thematic code (e.g., `404` for Economic Planning, `704` for Middle Class and Professional Groups).
    * `eu_code`: Specific codes for European integration (if applicable).

---

## Sample Data Structure

To assist in understanding the data pipeline, a sample of the processed input (`sample_data.csv`) is provided below and in the repository:

| text | text_en | cmp_code | eu_code | Description |
| :--- | :--- | :--- | :--- | :--- |
| "PREAMBLE" | NA | NA | NA | Structural element (Headline/Header) |
| "Our great middle class is hard-pressed." | NA | 704 | NA | Coded: Middle Class & Professional Groups |
| "We have a plan to build a strong... economy" | NA | 404 | NA | Coded: Economic Planning |
| "It is time for a new direction." | NA | 000 | NA | Coded: Non-thematic/Introductory |

> **Note on Coding:** > * `cmp_code: 000` refers to sentences that do not carry specific policy content (e.g., introductory remarks).
> * `NA` in `cmp_code` typically represents structural markers like "PREAMBLE" or headlines.

---

## Data Access

Due to licensing restrictions, we do not redistribute the full raw dataset in this repository.

Interested researchers can obtain the full dataset by following these steps:

1.  **Register:** Create a free account at the [Manifesto Project Signup Page](https://manifesto-project.wzb.eu/signup).
2.  **Download:** Access the datasets at [https://manifesto-project.wzb.eu/datasets](https://manifesto-project.wzb.eu/datasets).
3.  **Versions:** We utilized the **MPDS2025a** (Manifesto Project Dataset) and the associated **Manifesto Corpus** for text-level analysis.