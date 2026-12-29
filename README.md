# 🚗 ParkDetect: Vision-Based Parking Occupancy Detection System

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-black?logo=flask&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)

A deep learning and computer vision web application that automatically detects **occupied** and **available** parking spaces from uploaded video feeds in real time. Built with **Flask**, **OpenCV**, and a custom-trained **CNN model (`cnn_model.h5`)**.

---

## ✨ Key Features

- **Automated Parking Slot Classification:** Uses a Convolutional Neural Network (`cnn_model.h5`) combined with OpenCV mask-based ROI extraction to classify individual parking spots as occupied or available.
- **Optimized Batch Inference:** Implements batched spot prediction (`model.predict` on `batch_input`) to significantly improve video frame processing speed.
- **Interactive Web Interface:** Clean Flask frontend (`prediction.html`) allowing users to upload parking lot videos and view occupancy analytics directly in the browser.
- **Real-Time Metrics:** Tracks total analyzed frames, parked count, available slots, and overall occupancy percentage.

---

## 📊 Sample Output Metrics

Tested locally on `parking_crop.mp4` (`http://127.0.0.1:5000`):

| Metric | Value |
| :--- | :--- |
| **Total Frames Analyzed** | 210 |
| **Occupied (Parked)** | 174 |
| **Available (Empty)** | 36 |
| **Occupancy Rate** | **82.86%** |

---

## 🛠️ Tech Stack

- **Backend:** Python, Flask
- **Deep Learning & Computer Vision:** TensorFlow / Keras, OpenCV, NumPy
- **Frontend:** HTML, CSS, JavaScript (Jinja2 Templates)
- **Tools:** VS Code, Git & GitHub

---

## 📁 Project Structure

```text
├── app.py                  # Flask server & video processing pipeline
├── util.py                 # Helper functions for spot detection & mask processing
├── cnn_model.h5            # Pre-trained CNN classification model
├── requirements.txt        # Python dependencies
├── templates/              # HTML templates (home, prediction, about, contact)
├── mask_crop.png           # ROI parking mask for cropped video
├── mask_1920_1080.png      # ROI parking mask for Full HD video
├── parking.ipynb           # Model training & experimentation notebook
└── .gitignore              # Excludes venv, large datasets, and uploaded videos
