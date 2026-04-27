from flask import Flask, render_template, request, redirect, session, url_for
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
from gradcam import generate_gradcam
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
import csv

app = Flask(__name__)
app.secret_key = "secret123"

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

IMG_SIZE = 224
class_names = ['glioma_tumor', 'meningioma_tumor', 'no_tumor', 'pituitary_tumor']

model = tf.keras.models.load_model("model.keras")

# ---------------- CSV INIT ----------------
if not os.path.exists("users.csv"):
    with open("users.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "name", "email", "password"])

if not os.path.exists("history.csv"):
    with open("history.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["user_id", "image_path", "result", "confidence", "date"])

# ---------------- REGISTER ----------------
@app.route("/register", methods=["GET", "POST"])
def register():
    error = None

    if request.method == "POST":
        name = request.form["name"]
        email = request.form["email"]
        password = request.form["password"]

        with open("users.csv", "r") as f:
            reader = csv.DictReader(f)
            users = list(reader)

            for row in users:
                if row["email"] == email:
                    error = "Email already registered"
                    return render_template("register.html", error=error)

        hashed_password = generate_password_hash(password)
        user_id = len(users) + 1

        with open("users.csv", "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([user_id, name, email, hashed_password])

        return redirect("/login")

    return render_template("register.html", error=error)

# ---------------- LOGIN ----------------
@app.route("/login", methods=["GET", "POST"])
def login():
    error = None

    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]

        with open("users.csv", "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["email"] == email and check_password_hash(row["password"], password):
                    session["user_id"] = row["id"]
                    session["name"] = row["name"]
                    return redirect(url_for("index"))

        error = "Invalid email or password"

    return render_template("login.html", error=error)

# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# ---------------- HOME ----------------
@app.route("/", methods=["GET", "POST"])
def index():

    if "user_id" not in session:
        return redirect(url_for("login"))

    # ===== DEFAULT VALUES =====
    tumor = session.pop("tumor", None)
    confidence = session.pop("confidence", None)
    original = session.pop("original", None)
    heatmap = session.pop("heatmap", None)
    error = None

    # ================= POST (PREDICTION) =================
    if request.method == "POST":

        file = request.files.get("image")

        if file is None or file.filename == "":
            error = "Please upload an image"

        else:
            filename = str(len(os.listdir(UPLOAD_FOLDER))) + "_" + file.filename
            file_path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(file_path)

            img = cv2.imread(file_path)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            img_array = np.expand_dims(img_rgb, axis=0)
            img_array = preprocess_input(img_array)

            try:
                preds = model.predict(img_array)

                class_idx = np.argmax(preds[0])
                confidence = float(round(preds[0][class_idx] * 100, 2))
                tumor = class_names[class_idx]

                heatmap = generate_gradcam(
                    model,
                    img_array,
                    img_rgb,
                    class_idx,
                    layer_name="conv5_block3_out",
                    save_path=os.path.join(RESULT_FOLDER, filename)
                )

                original = file_path

                # ===== SAVE HISTORY =====
                with open("history.csv", "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        session["user_id"],
                        file_path,
                        tumor,
                        confidence,
                        datetime.now().strftime("%Y-%m-%d %H:%M")
                    ])

                # ===== STORE IN SESSION (IMPORTANT) =====
                session["tumor"] = tumor
                session["confidence"] = confidence
                session["original"] = original
                session["heatmap"] = heatmap

                return redirect(url_for("index"))

            except Exception as e:
                error = f"Model Error: {str(e)}"

    # ================= HISTORY =================
    history = []
    with open("history.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["user_id"] == str(session["user_id"]):
                history.append(row)

    history = history[::-1]

    # ================= USER INFO =================
    name = session["name"]
    email = ""

    with open("users.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["id"] == str(session["user_id"]):
                email = row["email"]
                break

    return render_template(
        "index.html",
        tumor=tumor,
        confidence=confidence,
        original=original,
        heatmap=heatmap,
        history=history,
        name=name,
        email=email,
        error=error
    )

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)