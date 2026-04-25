from ultralytics import YOLO

def train_pose_model():
    # Load a pretrained YOLOv11n-pose model
    # You can also use yolov8n-pose.pt
    model = YOLO('yolo11n-pose.pt') 

    # Train the model
    # data: path to the data.yaml file in your downloaded dataset
    # epochs: number of training iterations
    # imgsz: image size
    # device: 0 for GPU (RTX 4050), 'cpu' for CPU
    # Train the model with optimized hyperparameters
    results = model.train(
        data='dataset/data.yaml', 
        epochs=100,              # Increased epochs for better convergence
        imgsz=640, 
        device=0,               # RTX 4050
        project='results',
        name='tennis_pose_optimized',
        patience=20,            # More patience for fine-tuning
        batch=16,               # Smaller batch for better generalization
        
        # --- Advanced Augmentations ---
        mosaic=1.0,             # Combine images to handle various scales
        mixup=0.1,              # Blend images to reduce overfitting
        degrees=10.0,           # Slight rotation for different player angles
        translate=0.1,
        scale=0.5,
        shear=0.0,
        flipud=0.0,             # Tennis players are never upside down
        fliplr=0.5,             # Corrected from hflip
        
        # --- Loss & Performance Tuning ---
        pose=15.0,              # Increase pose loss weight (default 12.0)
        kobj=1.0,               # Keypoint objectness weight
        lr0=0.01,               # Initial learning rate
        warmup_epochs=3.0,      # Stabilize early training
        
        # --- Logging ---
        plots=True,
        save=True
    )

    print("Training completed!")
    print(f"Results saved to: {results.save_dir}")

if __name__ == "__main__":
    train_pose_model()
