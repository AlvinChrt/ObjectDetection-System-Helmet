import streamlit as st
import tempfile
import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# ==========================
# CONFIG
# ==========================
CONF_THRESHOLD = 0.6

st.set_page_config(page_title="Helmet Violation Detection", layout="wide")
st.title("Helmet Violation Detection (YOLOv8 + DeepSORT)")

# ==========================
# LOAD MODEL & TRACKER
# ==========================
model = YOLO("best.pt")

tracker = DeepSort(
    max_age=30,
    n_init=3,
    max_iou_distance=0.7
)

# ==========================
# UI
# ==========================
uploaded_video = st.file_uploader("Upload Video", type=["mp4", "avi", "mov"])

if uploaded_video:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_video.read())

    cap = cv2.VideoCapture(tfile.name)

    stframe = st.empty()
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🚦 Total Unique Violators")
        violator_count_display = st.empty()

    with col2:
        st.markdown("### ℹ️ Info")
        st.write("Class: without_helm")

    # ==========================
    # UNIQUE VIOLATOR STORAGE
    # ==========================
    violator_ids = set()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(frame, conf=CONF_THRESHOLD, verbose=False)[0]

        detections = []

        if results.boxes is not None:
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = model.names[cls]

                detections.append([
                    [x1, y1, x2 - x1, y2 - y1],
                    conf,
                    label
                ])

        tracks = tracker.update_tracks(detections, frame=frame)

        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            label = track.get_det_class()
            l, t, r, b = map(int, track.to_ltrb())

            if label == "without_helm":
                violator_ids.add(track_id)
                color = (0, 0, 255)
            else:
                color = (0, 255, 0)

            cv2.rectangle(frame, (l, t), (r, b), color, 2)
            cv2.putText(
                frame,
                f"ID {track_id} - {label}",
                (l, t - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        violator_count_display.metric(
            label="Unique Violators",
            value=len(violator_ids)
        )

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        stframe.image(frame_rgb, channels="RGB")

    cap.release()
    st.success("Video processing finished.")