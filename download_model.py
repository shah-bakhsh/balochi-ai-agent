import os
import sys
import requests
from dotenv import load_dotenv

# Ensure UTF-8 output
sys.stdout.reconfigure(encoding='utf-8')

# Load environment variables
load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    print("Error: HF_TOKEN environment variable not set. Please define it in your environment or .env file.")
    sys.exit(1)

headers = {"Authorization": f"Bearer {HF_TOKEN}"}

model_id = "Bakhteyar/Balochi-Model"
dest_dir = r"C:\Users\Shah Bakhsh\Desktop\balochi_ai_agent\models\Balochi_Model"
os.makedirs(dest_dir, exist_ok=True)

files = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "source.spm",
    "target.spm",
    "tokenizer_config.json",
    "vocab.json"
]

print(f"Downloading files for {model_id} to {dest_dir}...")
sys.stdout.flush()

for filename in files:
    file_url = f"https://huggingface.co/{model_id}/resolve/main/{filename}"
    dest_path = os.path.join(dest_dir, filename)
    
    print(f"\nDownloading {filename}...")
    sys.stdout.flush()
    try:
        response = requests.get(file_url, headers=headers, stream=True, timeout=30)
        if response.status_code != 200:
            print(f"Failed to download {filename}: HTTP {response.status_code}")
            continue
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        last_printed_percent = -1
        
        with open(dest_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=65536): # larger chunk size
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = int((downloaded / total_size) * 100)
                        if percent % 10 == 0 and percent != last_printed_percent:
                            print(f"{filename}: {percent}% downloaded")
                            sys.stdout.flush()
                            last_printed_percent = percent
        print(f"Finished {filename} successfully.")
        sys.stdout.flush()
    except Exception as e:
        print(f"Error downloading {filename}: {e}")
        sys.stdout.flush()

print("\nAll downloads finished.")
sys.stdout.flush()
