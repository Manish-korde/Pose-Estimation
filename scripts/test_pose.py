import cv2
from ultralytics import YOLO

def run_inference(source='https://ultralytics.com/images/bus.jpg'):
    # Load the trained model
    # Use 'yolo11n-pose.pt' for initial testing, 
    # then switch to 'results/yoga_pose_training/weights/best.pt' after training
    model_path = 'yolo11n-pose.pt' 
    model = YOLO(model_path)

    # Run inference
    results = model(source, save=True, show=True, conf=0.5)

    print(f"Inference results saved to: {results[0].save_dir}")

if __name__ == "__main__":
    # You can pass an image path, video path, or '0' for webcam
    run_inference()
