from ultralytics import YOLO
import torch

torch.cuda.empty_cache()

if __name__ == '__main__':
    # Load a model
    model = YOLO("yolov8m-pose.pt")

    # Train the model
    results = model.train(data="hands_pose.yaml", epochs=250, batch=16, imgsz=320, project="hands", name="hands_1", pose=True,
                          kobj=2.0, workers=12)