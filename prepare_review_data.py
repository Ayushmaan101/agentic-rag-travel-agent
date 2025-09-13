# prepare_review_data.py (Global Dataset Version)

import kaggle
import pandas as pd
import zipfile
import os

def prepare_and_save_reviews(num_samples=5000):
    """
    Downloads a global hotel review dataset from Kaggle, processes it, and saves a sample.
    """
    # Using the new global dataset from Datafiniti
    dataset_name = "datafiniti/hotel-reviews"
    data_dir = "data"
    output_path = os.path.join(data_dir, "sampled_hotel_reviews.csv")
    
    # --- Download ---
    print(f"Downloading global dataset ({dataset_name}) from Kaggle...")
    kaggle.api.dataset_download_files(dataset_name, path=data_dir, unzip=False)
    
    # --- Dynamically find and unzip the downloaded file ---
    try:
        downloaded_zip_name = [f for f in os.listdir(data_dir) if f.endswith('.zip')][0]
        zip_file_path = os.path.join(data_dir, downloaded_zip_name)
    except IndexError:
        print("Error: No zip file found after download. Check Kaggle API setup.")
        return

    print(f"Unzipping {zip_file_path}...")
    # The CSV filename inside the zip is 'Datafiniti_Hotel_Reviews.csv'
    extracted_file_path = os.path.join(data_dir, "Datafiniti_Hotel_Reviews.csv")
    with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
        zip_ref.extractall(data_dir)
    
    # --- Process ---
    print(f"Loading and processing {extracted_file_path}...")
    df = pd.read_csv(extracted_file_path)

    # Handle potential missing data in text fields by filling with empty strings
    text_cols = ['name', 'address', 'city', 'province', 'country', 'reviews.title', 'reviews.text']
    for col in text_cols:
        df[col] = df[col].fillna('').astype(str)
        
    # The reviews.rating is out of 5, so we'll note that.
    df['reviews.rating'] = df['reviews.rating'].fillna(0)

    # Create a new comprehensive 'document' column for retrieval
    df['document'] = "Hotel: " + df['name'] + " in " + df['address'] + ", " + df['city'] + ", " + df['province'] + ", " + df['country'] + ". " \
                     + "Review Score: " + df['reviews.rating'].astype(str) + "/5. " \
                     + "Review Title: " + df['reviews.title'].str.strip() + ". " \
                     + "Review: " + df['reviews.text'].str.strip()

    # Select a sample, ensuring we don't request more than available
    if num_samples > len(df):
        num_samples = len(df)
        
    print(f"Sampling {num_samples} reviews...")
    sampled_df = df[['document']].sample(n=num_samples, random_state=42)
    
    # --- Save ---
    sampled_df.to_csv(output_path, index=False)
    
    # --- Cleanup ---
    print("Cleaning up temporary files...")
    os.remove(zip_file_path)
    os.remove(extracted_file_path)
    
    print(f"Successfully prepared and saved {num_samples} global reviews to {output_path}")

if __name__ == "__main__":
    prepare_and_save_reviews()