import os
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for, flash, session
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import random
import string
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'  # Change this to a random secret key

# =========================
# Configuration
# =========================
UPLOAD_FOLDER = "uploads"
MODEL_PATH = "cnn_model.h5"
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# =========================
# Load Model
# =========================
try:
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print("Model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# =========================
# Helper Functions
# =========================
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def generate_random_id(length=8):
    return ''.join(random.choices(string.ascii_letters + string.digits, k=length))

# =========================
# Image Preprocessing
# =========================
def preprocess_image(image):
    image_resized = cv2.resize(image, (128, 128))
    image_gray = cv2.cvtColor(image_resized, cv2.COLOR_BGR2GRAY)
    image_normalized = image_gray / 255.0
    image_input = np.expand_dims(image_normalized, axis=-1)
    return np.expand_dims(image_input, axis=0)

def predict_image(image):
    if model is None:
        return "Model not available", 0.0
    
    try:
        processed_image = preprocess_image(image)
        prob = float(model.predict(processed_image,)[0][0])
        status = "parked" if prob > 0.5 else "empty"
        confidence = prob if status == "parked" else (1.0 - prob)
        return status, round(confidence, 2)
    except Exception as e:
        print(f"Prediction error: {e}")
        return "Error during prediction", 0.0

# =========================
# Video Processing (Slot-by-Slot with Mask)
# =========================
def get_parking_spots_bboxes(connected_components):
    (totalLabels, label_ids, values, centroid) = connected_components
    slots = []
    for i in range(1, totalLabels):
        x1 = int(values[i, cv2.CC_STAT_LEFT])
        y1 = int(values[i, cv2.CC_STAT_TOP])
        w = int(values[i, cv2.CC_STAT_WIDTH])
        h = int(values[i, cv2.CC_STAT_HEIGHT])
        slots.append([x1, y1, w, h])
    return slots

def process_video(video_path, my_slot=None):
    if model is None:
        return {"results": ["Model not available. Please check if the model file exists."], "summary": {}}
    
    # Mask file load cheyadam (parking_crop.mp4 kosam)
    mask_path = "mask_crop.png"
    spots = []
    if os.path.exists(mask_path):
        mask = cv2.imread(mask_path, 0)
        connected_components = cv2.connectedComponentsWithStats(mask, 4, cv2.CV_32S)
        spots = get_parking_spots_bboxes(connected_components)

    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    if fps == 0:
        return {"results": ["Could not read video."], "summary": {}}

    interval = fps * 2  # Every 2 seconds
    frame_count = 0
    results = []
    total_parked = 0
    total_empty = 0
    slot_was_parked = False
    alert = None

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % interval == 0:
            time_sec = frame_count // fps

            # Mask unte prathi slot ni separate ga crop chesi check chestundi
            if spots:
                spot_images = []
                for (x, y, w, h) in spots:
                    spot_crop = frame[y:y + h, x:x + w]
                    if spot_crop.size == 0:
                        continue
                    processed = preprocess_image(spot_crop)[0]
                    spot_images.append(processed)

                if spot_images:
                    batch_input = np.array(spot_images)
                    probs = model.predict(batch_input, verbose=0).flatten()

                    frame_parked = int(np.sum(probs >0.5))
                    frame_empty = len(probs) - frame_parked
                    # Slot lock: alert when the car leaves the chosen slot
                    if my_slot and my_slot <= len(probs):
                        is_parked = probs[my_slot - 1] > 0.5
                        if slot_was_parked and not is_parked and alert is None:
                            alert = f"Alert: the car left slot {my_slot} at about {time_sec}s."
                        slot_was_parked = slot_was_parked or bool(is_parked)

                    conf_list = [float(p if p > 0.5 else 1.0 - p) for p in probs]
                    avg_conf = round(sum(conf_list) / len(conf_list), 2)
                else:
                    frame_parked, frame_empty, avg_conf = 0, 0, 0.0

                total_parked += frame_parked
                total_empty += frame_empty
                print(f"Processing {time_sec}s -> Parked: {frame_parked}, Empty: {frame_empty}")

                results.append({
                    "time": time_sec,
                    "status": f"Parked: {frame_parked}, Empty: {frame_empty}",
                    "confidence": round(avg_conf * 100)
                })
            else:
                # Mask lekapothe whole frame prediction (fallback)
                status, conf = predict_image(frame)
                results.append({
                    "time": time_sec,
                    "status": status,
                    "confidence": round(conf * 100)
                })
                if status == "parked":
                    total_parked += 1
                else:
                    total_empty += 1

        frame_count += 1

    cap.release()
    num_frames = len(results)
    if num_frames > 0 and spots:
        total_slots = len(spots)
        avg_parked = round(total_parked / num_frames)
        avg_empty = total_slots - avg_parked
        parked_percentage = (total_parked / (total_parked + total_empty)) * 100
        empty_percentage = 100 - parked_percentage
        summary = {
            "total_checks": total_slots,
            "parked_count": avg_parked,
            "empty_count": avg_empty,
            "parked_percentage": round(parked_percentage, 2),
            "empty_percentage": round(empty_percentage, 2)
        }
        if my_slot:
            if my_slot > total_slots:
                alert = f"Slot {my_slot} does not exist. Choose 1 to {total_slots}."
            elif not slot_was_parked:
                alert = f"No car was detected in slot {my_slot}."
            elif alert is None:
                alert = f"Slot {my_slot} is safe: no departure detected."
        return {"results": results, "summary": summary, "alert": alert}
    else:
        return {"results": ["No frames were processed."], "summary": {}}
    # =========================
# Routes
# =========================
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    if request.method == "POST":
        if "video" not in request.files:
            flash("No file uploaded.", "error")
            return render_template("prediction.html", results=None)

        file = request.files["video"]

        if file.filename == "":
            flash("No selected file.", "error")
            return render_template("prediction.html", results=None)

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)
            
            # Process video
            my_slot = request.form.get("my_slot", type=int)
            if my_slot is not None and my_slot < 1:
                my_slot = None
            results = process_video(filepath, my_slot)
            
            # Clean up uploaded file
            os.remove(filepath)
            
            return render_template("prediction.html", results=results)
        else:
            flash("Invalid file format. Please upload MP4, AVI, or MOV files.", "error")
            return render_template("prediction.html", results=None)
    
    return render_template("prediction.html", results=None)

@app.route("/send_contact", methods=["POST"])
def send_contact():
    name = request.form.get("name")
    email = request.form.get("email")
    message = request.form.get("message")
    flash(f"Thank you for your message, {name}! We'll get back to you soon.", "success")
    return redirect(url_for("contact"))

# =========================
# Run App
# =========================
if __name__ == "__main__":
    app.run(debug=True)