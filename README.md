# Ministral-3B SFT

This repo demonstrates Supervised Fine-Tuning (SFT) on Chain-of-Thought Data of the [Ministral-3B-Instruct](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) model using a Multi-domain Visual Question Answering (VQA) dataset enriched with Chain-of-Thought (CoT) reasoning.

## Overview

The notebook `Ministral-3B-SFT.ipynb` performs the following steps:
1.  **Data Loading**: Loads the `dutta18/multi-domain-VQA-12K` dataset from Hugging Face.
2.  **CoT Integration**: Merges locally stored Chain-of-Thought reasoning data (from pickle files) into the dataset.
3.  **Preprocessing**:
    -   Filters the dataset for specific reasoning types (e.g., "quantity").
    -   Formats the data into a conversation format suitable for the model (System prompt, User query + Image, Assistant response).
4.  **Model Setup**: Loads the `mistralai/Ministral-3-3B-Instruct-2512-BF16` model.
5.  **Training**: Fine-tunes the model using `SFTTrainer` from the `trl` library.

## Prerequisites

Ensure you have the following libraries installed:

-   `torch`
-   `transformers`
-   `peft`
-   `datasets`
-   `trl`
-   `bitsandbytes`
-   `Pillow`
-   `numpy`
-   `tqdm`

## Data Requirements

The notebook expects local pickle files containing Chain-of-Thought data. You will need to adjust the paths in the notebook to point to your local data location if they differ from:
-   `/home/user/COT-Data-Multidomain-12K/COT-train-set-12K.pkl`
-   `/home/user/COT-Data-Multidomain-12K/COT-val-set-12K.pkl`

## Usage

1.  Open `Ministral-3B-SFT.ipynb`.
2.  Ensure the CoT data paths are correct.
3.  Run the cells to start the fine-tuning process.

## References

-   **Base Model**: Ministral-3-3B-Instruct-2512-BF16
-   **Dataset**: dutta18/multi-domain-VQA-12K
-   **Inspiration**: Hugging Face TRL Example