import requests
import os
import tarfile
import pandas as pd
from tqdm import tqdm
import argparse
from pathlib import Path

try:
    from datasets import load_dataset
    import soundfile as sf
except Exception:
    load_dataset = None

# -----------------------------
# 1️⃣ CONFIGURATION
# -----------------------------

API_KEY = "YOUR API KEY"  # 🔹 Replace this with your Mozilla API key
DATASET_ID = "cmflnuzw414x7bnapn6iycjnv"  # Common Voice Scripted Speech 23.0 - Bengali
BASE_URL = f"https://datacollective.mozillafoundation.org/api/datasets/{DATASET_ID}/download"

OUTPUT_DIR = "CommonVoice_Bengali_23_0"
TAR_FILE = f"{OUTPUT_DIR}.tar.gz"
SAMPLE_SIZE = 500  # Number of samples for small subset (optional)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# 2️⃣ CREATE DOWNLOAD SESSION
# -----------------------------

parser = argparse.ArgumentParser(description="Download Common Voice Bengali dataset")
parser.add_argument("--small", type=int, default=None, help="Download a small subset per split using Hugging Face (bypass 24GB tar)")
args, _ = parser.parse_known_args()

if args.small and load_dataset is not None:
    print(f"🔹 Small-subset mode: downloading {args.small} samples per split via Hugging Face")
    out_root = Path(OUTPUT_DIR)
    clips_dir = out_root / "clips"
    out_root.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)

    splits = {"train": "train", "dev": "validation", "test": "test"}
    for name, hf_split in splits.items():
        try:
            ds = load_dataset("mozilla-foundation/common_voice_16_1", "bn", split=hf_split)
        except Exception as e:
            print(f"❌ Failed to load split {hf_split}: {e}")
            continue

        limit = min(args.small, len(ds))
        rows = []
        for i in tqdm(range(limit), desc=f"Saving {name}"):
            ex = ds[i]
            # Ensure audio exists
            audio = ex.get("audio")
            sentence = ex.get("sentence", "")
            gender = ex.get("gender", "unknown")
            accent = ex.get("accent", "unknown")
            # Write wav file
            wav_path = clips_dir / f"{name}_{i:06d}.wav"
            try:
                if hasattr(audio, "array") and hasattr(audio, "sampling_rate"):
                    sf.write(str(wav_path), audio.array, audio.sampling_rate)
                else:
                    # If array missing, skip
                    continue
            except Exception:
                continue

            rows.append({
                "path": wav_path.name,
                "sentence": sentence,
                "gender": gender if gender else "unknown",
                "accent": accent if accent else "unknown",
            })

        # Write TSV
        tsv_path = out_root / ("train.tsv" if name == "train" else ("dev.tsv" if name == "dev" else "test.tsv"))
        pd.DataFrame(rows).to_csv(tsv_path, sep="\t", index=False)
        print(f"✅ Wrote {len(rows)} rows to {tsv_path}")

    # Also create small subset TSV explicitly
    train_tsv = out_root / "train.tsv"
    if train_tsv.exists():
        df = pd.read_csv(train_tsv, sep="\t")
        df.head(min(SAMPLE_SIZE, len(df))).to_csv(out_root / "train_small.tsv", sep="\t", index=False)
    print("🎉 Small subset ready. You can now build metadata.")
    raise SystemExit(0)

print("🔹 Creating download session...")
headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

response = requests.post(BASE_URL, headers=headers)
print("Response status:", response.status_code)
print("Response text:", response.text)

if response.status_code != 200:
    raise Exception(f"Failed to create session: {response.status_code}, {response.text}")

# ✅ FIXED LINE: use 'downloadToken' instead of 'token'
response_json = response.json()
download_token = response_json.get("downloadToken")
download_url = response_json.get("downloadUrl")

if not download_token:
    raise Exception(f"No download token found in response: {response_json}")

print(f"✅ Download token received: {download_token}")
print(f"🔗 Download URL: {download_url}")

# -----------------------------
# 3️⃣ DOWNLOAD DATASET FILE
# -----------------------------

download_url = f"{BASE_URL}/{download_token}"
print(f"🔹 Downloading dataset from: {download_url}")

with requests.get(download_url, headers=headers, stream=True) as r:
    r.raise_for_status()
    total = int(r.headers.get("content-length", 0))
    with open(TAR_FILE, "wb") as f, tqdm(
        total=total if total > 0 else None,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc="Downloading",
        ncols=80
    ) as pbar:
        for chunk in r.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))

print(f"✅ Download complete: {TAR_FILE}")

# -----------------------------
# 4️⃣ EXTRACT DATASET
# -----------------------------

print("🔹 Extracting dataset...")
with tarfile.open(TAR_FILE, "r:gz") as tar:
    tar.extractall(OUTPUT_DIR)

print(f"✅ Extracted to: {OUTPUT_DIR}")

# -----------------------------
# 5️⃣ OPTIONAL: CREATE SMALL SUBSET
# -----------------------------

tsv_path = os.path.join(OUTPUT_DIR, "train.tsv")
if os.path.exists(tsv_path):
    print(f"🔹 Creating small subset of {SAMPLE_SIZE} samples...")

    df = pd.read_csv(tsv_path, sep="\t")
    small_df = df.head(SAMPLE_SIZE)
    small_tsv_path = os.path.join(OUTPUT_DIR, "train_small.tsv")
    small_df.to_csv(small_tsv_path, sep="\t", index=False)

    print(f"✅ Small subset saved to: {small_tsv_path}")
else:
    print("⚠️ Could not find train.tsv — please check extracted files manually.")

print("🎉 Done! You can now use the subset for your ASR preprocessing.")
