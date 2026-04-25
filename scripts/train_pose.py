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
    results = model.train(
        data='dataset/data.yaml', 
        epochs=50, 
        imgsz=640, 
        device=0,
        project='results',
        name='yoga_pose_training'
    )

    print("Training completed!")
    print(f"Results saved to: {results.save_dir}")

if __name__ == "__main__":
    train_pose_model()
