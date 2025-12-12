# app.py
from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os

# ใช้ __file__ เพื่อหาพาธไฟล์ปัจจุบัน
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")

# โหลดโมเดล (ควรตรวจสอบว่าไฟล์มีจริงก่อนรัน)
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
model = joblib.load(MODEL_PATH)

FEATURES = ["MedInc","HouseAge","AveRooms","AveBedrms","Population","AveOccup","Latitude","Longitude"]

app = Flask(__name__, template_folder="templates")


@app.get("/health")
def health():
    return {"ok": True, "features": FEATURES}


@app.post("/predict")
def predict():
    # รับ JSON แบบ {"features": [ ...8 ค่า... ]}
    data = request.get_json(silent=True) or {}
    x = data.get("features")
    if not isinstance(x, (list, tuple)) or len(x) != len(FEATURES):
        return jsonify(error=f"Expected {len(FEATURES)} features: {FEATURES}"), 400
    try:
        X = np.array([list(map(float, x))], dtype=float)
        yhat = model.predict(X)
        # yhat อาจเป็น array; คืนค่าเป็น scalar หรือ list ตามต้องการ
        pred = float(yhat[0])
        return jsonify(prediction=pred)
    except Exception as e:
        return jsonify(error=str(e)), 500


@app.route("/", methods=["GET", "POST"])
def main():
    if request.method == "GET":
        return render_template("main.html")
    # POST: อ่านค่าจากฟอร์ม (ชื่อ input ต้องตรงกับ FEATURES)
    try:
        vals = [float(request.form.get(f, "")) for f in FEATURES]
    except ValueError:
        return render_template("main.html", error="กรุณากรอกตัวเลขให้ถูกต้องสำหรับทุกฟีเจอร์")
    pred = model.predict(np.array([vals], dtype=float)).tolist()[0]
    return render_template("main.html", prediction=pred)


if __name__ == "__main__":
    # ระวัง: อย่าใช้ debug=True ใน production
    app.run(debug=True)
