import os
from roboflow import Roboflow

# Replace with your Roboflow API Key
ROBOFLOW_API_KEY = "9ihCZ2HAepJmOu0hoJiC"

def download_dataset():
    if ROBOFLOW_API_KEY == "YOUR_API_KEY_HERE":
        print("Please replace YOUR_API_KEY_HERE with your actual Roboflow API key.")
        return

    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    # New Dataset: Tennis Pose Estimation
    project = rf.workspace("degree-n9l9m").project("tennis-pose-estimation-erpft")
    version = project.version(2) 
    
    # Download in YOLO v8 format to the 'dataset' folder
    dataset = version.download("yolov8", location="dataset")
    
    print(f"Dataset downloaded to: {dataset.location}")

if __name__ == "__main__":
    download_dataset()
