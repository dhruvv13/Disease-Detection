import os
import shutil

# --- APNA PATH YAHAN DAALO ---
DATASET_PATH = r"C:\Users\dhruv\OneDrive\Desktop\Project" 

# Classes jinko check karna hai
folders_to_check = ["NORMAL", "PNEUMONIA"]

print(f"📂 Checking folders in: {DATASET_PATH}...\n")

for folder_name in folders_to_check:
    # Example: .../Project/NORMAL
    outer_folder = os.path.join(DATASET_PATH, folder_name)
    
    # Example: .../Project/NORMAL/NORMAL (Nested wala)
    inner_folder = os.path.join(outer_folder, folder_name) 

    # Check agar Nested folder exist karta hai
    if os.path.exists(inner_folder):
        print(f"⚠️ Nested folder found in {folder_name}! Fixing...")
        
        # Files dhoondo
        files = os.listdir(inner_folder)
        count = 0
        
        for file in files:
            src = os.path.join(inner_folder, file)
            dst = os.path.join(outer_folder, file)
            
            # Sirf files move karo (folders nahi)
            if os.path.isfile(src):
                shutil.move(src, dst)
                count += 1
        
        print(f"✅ Moved {count} images from {folder_name}/{folder_name} to {folder_name}/")
        
        # Khali nested folder uda do
        try:
            os.rmdir(inner_folder)
            print(f"🗑️ Deleted empty folder: {inner_folder}")
        except:
            print(f"⚠️ Could not delete {inner_folder}, maybe not empty?")
            
    else:
        print(f"✅ {folder_name} folder is already OK (No nesting found).")

print("\n🎉 DONE! Folder structure is fixed. Ab Training script chala sakte ho.")