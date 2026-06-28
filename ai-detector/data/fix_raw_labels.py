"""
data/fix_raw_labels.py
─────────────────────────────────────────────────────────────────────
One-time fix for CIFAKE images downloaded with inverted labels
(before the bug was fixed in download_hf_datasets.py).

ONLY run this if your cifake files were downloaded with the OLD buggy script.
If you re-download with the fixed script, SKIP this step.

Usage:
  python data/fix_raw_labels.py
"""

from pathlib import Path
import shutil

RAW_AI   = Path("data/raw/ai")
RAW_REAL = Path("data/raw/real")
TMP_DIR  = Path("data/raw_tmp")

def swap_prefix(prefix: str):
    print(f"\n🔄 Swapping {prefix} images...")
    
    # 1. Create tmp directories
    tmp_ai = TMP_DIR / "ai"
    tmp_real = TMP_DIR / "real"
    tmp_ai.mkdir(parents=True, exist_ok=True)
    tmp_real.mkdir(parents=True, exist_ok=True)
    
    # 2. Move files matching the prefix from RAW_AI to tmp_real (since they are actually REAL)
    ai_files = list(RAW_AI.glob(f"{prefix}_*.jpg"))
    for f in ai_files:
        shutil.move(f, tmp_real / f.name)
        
    # 3. Move files matching the prefix from RAW_REAL to tmp_ai (since they are actually AI)
    real_files = list(RAW_REAL.glob(f"{prefix}_*.jpg"))
    for f in real_files:
        shutil.move(f, tmp_ai / f.name)
        
    # 4. Move them back to their correct final destinations
    corrected_ai = list(tmp_ai.glob(f"{prefix}_*.jpg"))
    for f in corrected_ai:
        shutil.move(f, RAW_AI / f.name)
        
    corrected_real = list(tmp_real.glob(f"{prefix}_*.jpg"))
    for f in corrected_real:
        shutil.move(f, RAW_REAL / f.name)
        
    print(f"   Done swapping {prefix}. Moved {len(ai_files)} files to RAW_REAL and {len(real_files)} files to RAW_AI.")

if __name__ == "__main__":
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    
    swap_prefix("cifake")
    # ArtiFact labels were correct in download_hf_datasets.py — do not swap.
    
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    
    print("\n✅ Raw label fixing complete!")
