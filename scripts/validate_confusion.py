import os
from ultralytics import YOLO
import torch

def validate_specific_confusion():
    # Path to the best model (use optimized weights if available)
    model_path = 'results/tennis_pose_optimized/weights/best.pt'
    if not os.path.exists(model_path):
        # Fallback to current best if optimized doesn't exist yet
        model_path = 'models/tennis_pose_best.pt'
        print(f"Using fallback model: {model_path}")

    model = YOLO(model_path)

    print("\n--- Running Detailed Validation ---")
    results = model.val(data='dataset/data.yaml', split='test') # Using test split for final check

    # Access the confusion matrix
    # names: {0: 'Backhand', 1: 'Forehand', 2: 'Ready_Position', 3: 'Serve'}
    names = model.names
    cm = results.confusion_matrix.matrix
    
    print("\n--- Class Confusion Analysis ---")
    backhand_idx = 0
    serve_idx = 3
    
    # In confusion matrix cm[pred][true]
    serve_as_backhand = cm[backhand_idx][serve_idx]
    true_serves = cm[:, serve_idx].sum()
    
    print(f"Total True Serves in Test Set: {true_serves}")
    print(f"Serves misclassified as Backhand: {serve_as_backhand}")
    
    if true_serves > 0:
        error_rate = (serve_as_backhand / true_serves) * 100
        print(f"Serve -> Backhand Error Rate: {error_rate:.2f}%")
        
        if error_rate > 10:
            print("⚠️ WARNING: Significant confusion detected between Serve and Backhand.")
            print("Action: Consider adding more 'Serve' images with diverse side-profiles.")
        else:
            print("✅ Serve vs Backhand confusion is within acceptable limits.")

if __name__ == "__main__":
    validate_specific_confusion()
