import streamlit as st
import cv2
import numpy as np
import tempfile
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# =========================
# CONFIG
# =========================
MODEL_PATH = "best.pt"     # path model YOLOv8
CONF_THRESHOLD = 0.5
IMG_SIZE = 640

MIN_TRACK_FRAMES = 5       # filter ID sementara
MAX_AGE = 60

# =========================
# STREAMLIT UI
# =========================
st.set_page_config(page_title="Helmet Detection", layout="wide")
st.title("🚦 Deteksi Helm Pengendara Motor")

uploaded_video = st.file_uploader(
    "Upload video (.mp4)",
    type=["mp4"]
)

# =========================
# LOAD MODEL & TRACKER
# =========================
@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()

tracker = DeepSort(
    max_age=MAX_AGE,
    n_init=3,
    max_iou_distance=0.7
)

# =========================
# MAIN PROCESS
# =========================
if uploaded_video is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_video.read())

    cap = cv2.VideoCapture(tfile.name)

    stframe = st.empty()

    helmet_ids = set()
    no_helmet_ids = set()
    track_life = {}

    st.markdown("### 📊 Hasil Counting")

    col1, col2 = st.columns(2)
    with col1:
        helmet_metric = st.metric("✅ Menggunakan Helm", 0)
    with col2:
        no_helmet_metric = st.metric("❌ Tanpa Helm", 0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (IMG_SIZE, int(frame.shape[0] * IMG_SIZE / frame.shape[1])))

        # =========================
        # YOLO DETECTION
        # =========================
        results = model(frame, conf=CONF_THRESHOLD, verbose=False)[0]

        detections = []

        if results.boxes is not None:
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = model.names[cls_id]

                detections.append((
                    [x1, y1, x2 - x1, y2 - y1],
                    conf,
                    cls_name
                ))

        # =========================
        # DEEPSORT TRACKING
        # =========================
        tracks = tracker.update_tracks(detections, frame=frame)

        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            l, t, r, b = map(int, track.to_ltrb())

            class_name = track.get_det_class()

            # umur track
            track_life[track_id] = track_life.get(track_id, 0) + 1
            if track_life[track_id] < MIN_TRACK_FRAMES:
                continue

            # =========================
            # COLOR & COUNTING
            # =========================
            if class_name == "without_helm":
                color = (0, 0, 255)  # merah
                no_helmet_ids.add(track_id)

            elif class_name == "with_helm":
                color = (0, 255, 0)  # hijau
                helmet_ids.add(track_id)

            else:
                color = (255, 255, 255)

            # =========================
            # DRAW
            # =========================
            cv2.rectangle(frame, (l, t), (r, b), color, 2)
            label = f"{class_name} | ID {track_id}"
            cv2.putText(
                frame,
                label,
                (l, t - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        # =========================
        # UPDATE METRICS
        # =========================
        helmet_metric.metric(
            "✅ Menggunakan Helm",
            len(helmet_ids)
        )
        no_helmet_metric.metric(
            "❌ Tanpa Helm",
            len(no_helmet_ids)
        )

        # =========================
        # DISPLAY
        # =========================
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        stframe.image(frame_rgb, channels="RGB", use_container_width=True)

    cap.release()
