# prepare_qa_data.py (Corrected with user-provided info)

from datasets import load_dataset
import pandas as pd

def prepare_and_save_qa_dataset(num_samples=1500, output_path="data/tourism_qa_train.jsonl"):
    """
    Loads the Travel-QA dataset, samples it, formats it, and saves it as a JSON Lines file.
    """
    dataset_name = "JasleenSingh91/Travel-QA"
    print(f"Loading {dataset_name} dataset...")
    
    dataset = load_dataset(dataset_name, split="train")
    
    if num_samples > len(dataset):
        num_samples = len(dataset)
            
    print(f"Sampling {num_samples} records...")
    sampled_dataset = dataset.shuffle(seed=42).select(range(num_samples))
    
    df = sampled_dataset.to_pandas()
    
    # FINAL CORRECTION: Using the correct column names 'Question' and 'Response' from the screenshot.
    df['text'] = df.apply(lambda row: f"<s>[INST] {row['Question']} [/INST] {row['Response']} </s>", axis=1)

    # Save only the 'text' column to a JSON Lines file
    df[['text']].to_json(output_path, orient='records', lines=True)
    
    print(f"Successfully prepared and saved {num_samples} Q&A pairs to {output_path}")

if __name__ == "__main__":
    prepare_and_save_qa_dataset()