"""
Scrapes data from Wikipedia using BrightData API based on keywords.
"""

import os
import json
import glob
import requests
import pandas as pd
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure pandas
pd.options.mode.chained_assignment = None

def trigger_snapshot(keywords_df):
    """
    Triggers a new snapshot creation on BrightData for the given keywords.
    """
    params = {
        "dataset_id": "gd_lr9978962kkjr3nx49",
        "include_errors": "true",
        "type": "discover_new",
        "discover_by": "keyword",
    }

    headers = {
        'Authorization': 'Bearer ' + os.getenv('BRIGHTDATA_API_KEY'),
        'Content-Type': 'application/json',
    }

    json_data = []
    for ind in keywords_df.index:
        json_data.append({
            "keyword": keywords_df.loc[ind, "Keyword"],
            "pages_load": str(keywords_df.loc[ind, "Pages"])
        })

    response = requests.post(
        'https://api.brightdata.com/datasets/v3/trigger',
        params=params,
        headers=headers,
        json=json_data
    )
    
    try:
        result = json.loads(response.content)
        snapshot_id = result.get("snapshot_id")
        if snapshot_id:
            print(f"Snapshot triggered successfully. ID: {snapshot_id}")
            return snapshot_id
        else:
            print(f"Error triggering snapshot: {result}")
            return None
    except json.JSONDecodeError:
        print(f"Failed to decode response: {response.content}")
        return None

def check_snapshot_status(snapshot_id):
    """
    Checks the status of the snapshot.
    """
    headers = {
        'Authorization': 'Bearer ' + os.getenv('BRIGHTDATA_API_KEY'),
    }
    
    response = requests.get(
        f'https://api.brightdata.com/datasets/v3/progress/{snapshot_id}',
        headers=headers
    )
    
    try:
        status = response.json().get('status')
        return status
    except json.JSONDecodeError:
        print(f"Failed to get status for snapshot {snapshot_id}")
        return None

def download_snapshot(snapshot_id, output_dir):
    """
    Downloads the snapshot data to the specified directory.
    """
    headers = {
        'Authorization': 'Bearer ' + os.getenv('BRIGHTDATA_API_KEY'),
        'Content-Type': 'application/json',
    }
    
    print(f"Downloading snapshot {snapshot_id}...")
    response = requests.get(
        f'https://api.brightdata.com/datasets/v3/snapshot/{snapshot_id}',
        headers=headers
    )

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    output_file = os.path.join(output_dir, "data.txt")
    with open(output_file, "wb") as f:
        f.write(response.content)
    print(f"Data saved to {output_file}")

def main():
    snapshot_storage_file = os.getenv("SNAPSHOT_STORAGE_FILE", "snapshot.txt")
    dataset_storage_folder = os.getenv("DATASET_STORAGE_FOLDER", "datasets/")

    # Check if snapshot ID exists locally
    if not os.path.isfile(snapshot_storage_file):
        print("No existing snapshot found. Triggering new scrape...")
        keywords = pd.read_excel("keywords.xlsx")
        snapshot_id = trigger_snapshot(keywords)
        
        if snapshot_id:
            with open(snapshot_storage_file, "w") as f:
                f.write(str(snapshot_id))
    else:
        # Clean up previous data
        files = glob.glob(os.path.join(dataset_storage_folder, "*"))
        for f in files:
            try:
                os.remove(f)
            except OSError as e:
                print(f"Error deleting file {f}: {e}")

        with open(snapshot_storage_file, "r") as f:
            snapshot_id = f.read().strip()

        print(f"Checking status for snapshot ID: {snapshot_id}")
        status = check_snapshot_status(snapshot_id)
        print(f"Current Status: {status}")

        if status == "ready":
            print("Snapshot is ready. Proceeding to download.")
            download_snapshot(snapshot_id, dataset_storage_folder)
        else:
            print("Snapshot is not ready yet. Please try again later.")

if __name__ == "__main__":
    main()