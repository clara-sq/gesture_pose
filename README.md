# Gesture Recognition

## 📊 Dataset Collection & Preprocessing
- Data collection and preprocessing
- Keypoint annotation
- Model: YOLOv8
- Environment: Python 3.11, PyTorch 1.13

---

## ⚙️ Training Parameters

### YOLOv8s-pose
| Parameter    | Value |
|--------------|-------|
| Batch size   | 14    |
| Learning rate| 0.01  |
| Epochs       | 300   |
| Workers      | 6     |
| Optimizer    | SGD   |

### YOLOv8n-pose
<img width="791" height="71" alt="image" src="https://github.com/user-attachments/assets/9eb0037d-0fa7-495b-9e9f-a93cff6e556e" />
<img width="780" height="68" alt="image" src="https://github.com/user-attachments/assets/ed7f5faa-d743-4752-9802-cb3185d0bb0f" />
<img width="767" height="67" alt="image" src="https://github.com/user-attachments/assets/1d70ce0c-2cdf-4667-be87-1f9401525e93" />

### YOLOv8m-pose
<img width="767" height="100" alt="image" src="https://github.com/user-attachments/assets/80ece669-b09c-457d-82d3-34af6bf4ff9b" />
<img width="764" height="100" alt="image" src="https://github.com/user-attachments/assets/baa249be-3cde-47e6-aeef-9b453b6f5d03" />

---

## 🏋️ Training Workflow
1. **Data Loading & Preprocessing**  
   - Convert JSON annotation files into YOLO format (`.txt`).  
   - Define YAML configuration file: dataset path, data split, number of keypoints, format, and class definitions.  
   - Input images and annotation files into YOLOv8 model.  

2. **Model Training**  
   - Train using the `ultralytics YOLOv8` package.  
   - Adjust training parameters including batch size, epochs, workers, etc.  

3. **Validation & Testing**  
   - Evaluate model performance on validation set.  
   - Monitor accuracy of keypoint detection and loss curves.  

4. **Result Visualization**  
   - Apply trained model to test images.  
   - Visualize keypoint detection results.  

---

## 📤 Outputs
<img width="858" height="246" alt="image" src="https://github.com/user-attachments/assets/b291a0e3-d049-4b7b-8c95-59167b20e19e" />
<img width="925" height="587" alt="image" src="https://github.com/user-attachments/assets/4700941e-5acb-4624-920a-5289b28e93bd" />
<img width="634" height="566" alt="image" src="https://github.com/user-attachments/assets/103e7a0f-6d04-4dbf-a05b-88576178cccc" />
<img width="564" height="564" alt="image" src="https://github.com/user-attachments/assets/f47f59e3-8328-4f52-876a-e0f95b60932e" />
<img width="771" height="437" alt="image" src="https://github.com/user-attachments/assets/390a8316-b8e2-4615-afd7-d626f471336d" />

---

## 🎯 Results
![Image](https://github.com/user-attachments/assets/129cf5c9-f0d4-4c2d-b7df-39bc92479d9e)
<img width="709" height="709" alt="image" src="https://github.com/user-attachments/assets/31f2e0d1-c73b-482c-8aec-e34e69417346" />
