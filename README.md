# 🚗 ParkDetect: Vision-Based Parking Occupancy Detection System

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-black?logo=flask&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)

A deep learning and computer vision web application that automatically detects **occupied** and **available** parking spaces from uploaded video feeds. Built with **Flask**, **OpenCV**, and a custom-trained **CNN model (`cnn_model.h5`)**.

---

## ✨ Key Features
## 📸 Screenshot

![ParkDetect result](result.png.png)
- **Automated Parking Slot Classification:** Uses a Convolutional Neural Network (`cnn_model.h5`) combined with OpenCV mask-based ROI extraction to classify individual parking spots as occupied or available.
- **Optimized Batch Inference:** Implements batched spot prediction (`model.predict` on `batch_input`) to significantly improve video frame processing speed.
- **Interactive Web Interface:** Clean Flask frontend (`prediction.html`) allowing users to upload parking lot videos and view occupancy analytics directly in the browser.
- **Occupancy Metrics:** Samples the video every 2 seconds and reports total slots, average occupied and available slots, and occupancy percentage.
- **Slot Lock Alert (basic protection):** Enter your slot number before analysing; the app reports if the car in that slot leaves. It does not identify vehicles or confirm theft.

---

## 📊 Sample Output Metrics

Tested locally on `parking_crop.mp4` (`http://127.0.0.1:5000`):

| Metric | Value |
| :--- | :--- |
| **Total Parking Slots** | 14 |
| **Avg. Occupied Slots** | 12 |
| **Avg. Available Slots** | 2 |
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
```

---

## 🚀 How to Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/Bhagya242656/Vision-Based-Parking-Occupancy-Detection-And-Protection-Using-CNNs.git
   cd Vision-Based-Parking-Occupancy-Detection-And-Protection-Using-CNNs
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Start the Flask server**
   ```bash
   python app.py
   ```

5. **Open in your browser**  
   Navigate to http://127.0.0.1:5000, upload a parking lot video (such as `parking_crop.mp4`), and view the occupancy predictions.

---

## 📝 Note on Large Files
To keep the repository lightweight and within GitHub's file size limits, virtual environments (`venv/`), raw training datasets (`clf-data/`), intermediate NumPy arrays (`X.npy`), and large video uploads (`uploads/`, `parking_1920_1080_loop.mp4`) are excluded via `.gitignore`.

---

## 👩‍💻 Author
**Bhagya Sri Ellapu**  
Final-Year B.Tech in Computer Science & Engineering  
GitHub: [@Bhagya242656](https://github.com/Bhagya242656)
