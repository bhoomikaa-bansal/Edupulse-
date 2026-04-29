import os
import requests
import zipfile

def download_oulad():
    print("Downloading OULAD dataset from UCI Machine Learning Repository...")
    url = "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip"
    target_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'raw')
    os.makedirs(target_dir, exist_ok=True)
    
    zip_path = os.path.join(target_dir, "dataset.zip")
    
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        with open(zip_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                
        print("Download complete. Extracting files...")
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(target_dir)
            
        print("Extraction complete.")
        # Clean up zip file
        os.remove(zip_path)
    except Exception as e:
        print(f"Error downloading dataset: {e}")

if __name__ == "__main__":
    download_oulad()
