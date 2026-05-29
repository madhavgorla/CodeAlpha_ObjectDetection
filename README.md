# 🎯 Object Detection & Tracking

### CodeAlpha AI Internship — Task 4

## 📌 Description
Real-time Object Detection and Tracking using OpenCV DNN
and MobileNet SSD pre-trained model. Detects and tracks
20+ object classes in real-time using webcam.

## ✨ Features
- Real-time webcam object detection
- 20+ object classes (person, car, bottle, chair etc.)
- Object tracking with unique IDs
- Tracking trail visualization
- FPS counter and live object dashboard
- Corner accent bounding boxes with confidence score

## 🛠️ Tech Stack
- Python 3.13
- OpenCV 4.x (DNN module)
- MobileNet SSD (Caffe pre-trained model)
- NumPy

## 📁 Project Files

| File | Description |
|------|-------------|
| `object_detection.py` | Main Python script |
| `deploy.prototxt` | MobileNet SSD model architecture/config |
| `mobilenet_iter_73000.caffemodel` | Pre-trained MobileNet SSD weights |
| `img.png` | Screenshot of the running app |
| `README.md` | Project documentation |

## 🏷️ Detectable Object Classes
background, aeroplane, bicycle, bird, boat, bottle, bus,
car, cat, chair, cow, diningtable, dog, horse, motorbike,
person, pottedplant, sheep, sofa, train, tvmonitor

## ⚙️ How It Works
1. Webcam captures live video frames
2. Each frame is passed through MobileNet SSD model
3. Model detects objects with bounding boxes
4. Custom tracker assigns unique IDs to each object
5. Tracking trail shows movement path of each object
6. Dashboard displays FPS and object counts in real time

## ▶️ How to Run

### Install dependencies:
```bash
pip install opencv-python numpy requests
```

### Download model files:
```bash
python -c "
import urllib.request
urllib.request.urlretrieve('https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt', 'deploy.prototxt')
urllib.request.urlretrieve('https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel', 'mobilenet_iter_73000.caffemodel')
print('Done!')
"
```

### Run the app:
```bash
python object_detection.py
```

### Controls:
- Press **Q** to quit the application

## 📸 Screenshot
![img.png](img.png)

## 👨‍💻 Author
Madhav Gorla — CodeAlpha AI Internship