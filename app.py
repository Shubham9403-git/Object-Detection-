from flask import Flask, render_template, request, jsonify
import base64, re
import cv2, numpy as np
from ultralytics import YOLO
from deepface import DeepFace
import mediapipe as mp

app = Flask(__name__)

yolo_model = YOLO("yolov8n.pt")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=2)

def to_py(v):
    if isinstance(v, (np.bool_,)): return bool(v)
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return float(v)
    if isinstance(v, (list, tuple)): return [to_py(x) for x in v]
    if isinstance(v, dict): return {str(k): to_py(v2) for k, v2 in v.items()}
    return v

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/species", methods=["POST"])
def detect_species():
    data = request.get_json()
    img = decode_image(data["image"])
    out = {"boxes": []}
    results = yolo_model(img)
    names = yolo_model.names
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        label = names.get(cls_id, str(cls_id))
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        out["boxes"].append({"label": label, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return jsonify(to_py(out))


@app.route("/hand", methods=["POST"])
def detect_hand():
    data = request.get_json()
    img = decode_image(data["image"])
    out = {"boxes": [], "hands": []}

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with mp_hands.Hands(static_image_mode=True, max_num_hands=2) as hands:
        res = hands.process(img_rgb)
        if res.multi_hand_landmarks and res.multi_handedness:
            for lm_set, handedness in zip(res.multi_hand_landmarks, res.multi_handedness):
                coords = []
                xs, ys = [], []
                for lm in lm_set.landmark:
                    x = lm.x
                    y = lm.y
                    coords.append({"x": x, "y": y})
                    xs.append(x)
                    ys.append(y)

                x_min, x_max = min(xs), max(xs)
                y_min, y_max = min(ys), max(ys)
                h, w = img.shape[:2]
                box = {
                    "x1": int(x_min * w),
                    "y1": int(y_min * h),
                    "x2": int(x_max * w),
                    "y2": int(y_max * h),
                }

                hand_label = handedness.classification[0].label

                finger_count, gesture = count_fingers_and_gesture(lm_set, hand_label)

                box["label"] = f"{hand_label} Hand - {finger_count} fingers ({gesture})"
                box["fingers"] = finger_count
                box["gesture"] = gesture

                out["boxes"].append(box)
                out["hands"].append(coords)

    return jsonify(to_py(out))


def count_fingers_and_gesture(lm_set, handedness):
    """Count raised fingers and classify gesture."""
    tips = [4, 8, 12, 16, 20]  
    mcp = [2, 5, 9, 13, 17]   
    landmarks = lm_set.landmark

    fingers_up = []

    # Thumb check
    if handedness == "Right":
        fingers_up.append(landmarks[tips[0]].x < landmarks[mcp[0]].x)
    else:
        fingers_up.append(landmarks[tips[0]].x > landmarks[mcp[0]].x)

    # Other fingers
    for i in range(1, 5):
        fingers_up.append(landmarks[tips[i]].y < landmarks[mcp[i]].y)

    count = sum(fingers_up)

    # Gesture classification
    gesture = "Unknown"
    if count == 0:
        gesture = "Fist"
    elif count == 5:
        gesture = "Open Palm"
    elif count == 1 and fingers_up[1]:
        gesture = "Pointing"
    elif count == 2 and fingers_up[1] and fingers_up[2]:
        gesture = "Victory"
    elif count == 1 and fingers_up[0]:
        gesture = "Thumbs Up"
    elif count == 1 and not fingers_up[0] and fingers_up[4]:
        gesture = "Pinky Up"
    elif count == 2 and fingers_up[0] and fingers_up[4]:
        gesture = "Call Me"
    elif count == 3 and fingers_up[1] and fingers_up[2] and fingers_up[3]:
        gesture = "Three Fingers 3"
    elif count == 4 and not fingers_up[0]:
        gesture = "Four Fingers 4"
    elif count == 2 and fingers_up[0] and fingers_up[1]:
        gesture = "Gun "
    elif count == 2 and fingers_up[0] and fingers_up[2]:
        gesture = "Rock "
    elif count == 2 and not fingers_up[0] and fingers_up[1] and fingers_up[4]:
        gesture = "OK "

    return count, gesture


@app.route("/age_gender", methods=["POST"])
def detect_age_gender():
    data = request.get_json()
    img = decode_image(data["image"])
    out = {"age": None, "gender": None, "boxes": []}
    try:
        result = DeepFace.analyze(img, actions=["age", "gender"], enforce_detection=False)
        r0 = result[0] if isinstance(result, list) else result

        out["age"] = int(r0.get("age", -1))
        g_raw = r0.get("gender", {})
        out["gender"] = max(g_raw, key=g_raw.get) if isinstance(g_raw, dict) else str(g_raw)

        if "region" in r0:
            reg = r0["region"]
            label_text = f'Age: {out["age"]}, Gender: {out["gender"]}'
            out["boxes"].append({
                "x1": reg["x"],
                "y1": reg["y"],
                "x2": reg["x"] + reg["w"],
                "y2": reg["y"] + reg["h"],
                "label": label_text
            })
    except Exception as e:
        out["error"] = str(e)
    return jsonify(to_py(out))


@app.route("/emotion", methods=["POST"])
def detect_emotion():
    data = request.get_json()
    img = decode_image(data["image"])
    out = {"emotion": None, "boxes": []}
    try:
        result = DeepFace.analyze(img, actions=["emotion"], enforce_detection=False)
        r0 = result[0] if isinstance(result, list) else result

        out["emotion"] = str(r0.get("dominant_emotion", ""))

        if "region" in r0:
            reg = r0["region"]
            label_text = f'Facial Expression: {out["emotion"]}'
            out["boxes"].append({
                "x1": reg["x"],
                "y1": reg["y"],
                "x2": reg["x"] + reg["w"],
                "y2": reg["y"] + reg["h"],
                "label": label_text
            })
    except Exception as e:
        out["error"] = str(e)
    return jsonify(to_py(out))


def decode_image(img_b64):
    img_b64 = re.sub(r"^data:image/.+;base64,", "", img_b64)
    nparr = np.frombuffer(base64.b64decode(img_b64), np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


if __name__ == "__main__":
    app.run(debug=True)
