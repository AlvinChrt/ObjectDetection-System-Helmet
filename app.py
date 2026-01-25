import streamlit as st
import cv2
import numpy as np
import tempfile
from ultralytics import YOLO

# =============================
# PAGE CONFIG
# =============================
st.set_page_config(
    page_title="Helmet Detection System",
    page_icon="🪖",
    layout="wide"
)

# =============================
# LOAD MODEL
# =============================
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

# =============================
# SIDEBAR
# =============================
st.sidebar.title("🪖 Helmet Detection")
menu = st.sidebar.radio(
    "Pilih Mode Deteksi",
    ["📸 Kamera", "🖼️ Foto", "🎥 Video", "ℹ️ Tentang Aplikasi"]
)

st.sidebar.markdown("---")

# =============================
# HEADER
# =============================
st.markdown(
    """
    <h2 style='text-align:center;'>Sistem Deteksi Penggunaan Helm Pengendara Motor</h2>
    <p style='text-align:center; color:gray;'>
    Menggunakan YOLOv8
    </p>
    """,
    unsafe_allow_html=True
)

# =============================
# CAMERA INPUT MODE
# =============================
if menu == "📸 Kamera":
    st.subheader("📸 Deteksi Helm Menggunakan Kamera")

    img_file = st.camera_input("Ambil gambar dari kamera")

    if img_file:
        bytes_data = img_file.getvalue()
        img = cv2.imdecode(
            np.frombuffer(bytes_data, np.uint8),
            cv2.IMREAD_COLOR
        )

        results = model(img, conf=0.5)[0]

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = model.names[int(box.cls[0])]

            color = (0, 255, 0) if cls == "with_helm" else (0, 0, 255)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                img,
                cls,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

        st.image(img, channels="BGR", caption="Hasil Deteksi")

# =============================
# IMAGE UPLOAD MODE
# =============================
elif menu == "🖼️ Foto":
    st.subheader("🖼️ Deteksi Helm dari Foto")

    img_file = st.file_uploader(
        "Upload gambar (.jpg / .png)",
        type=["jpg", "jpeg", "png"]
    )

    if img_file:
        bytes_data = img_file.read()
        img = cv2.imdecode(
            np.frombuffer(bytes_data, np.uint8),
            cv2.IMREAD_COLOR
        )

        results = model(img, conf=0.5)[0]

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = model.names[int(box.cls[0])]

            color = (0, 255, 0) if cls == "with_helm" else (0, 0, 255)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                img,
                cls,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

        st.image(img, channels="BGR", caption="Hasil Deteksi Foto")

# =============================
# VIDEO UPLOAD MODE
# =============================
elif menu == "🎥 Video":
    st.subheader("🎥 Deteksi Helm dari Video")

    video_file = st.file_uploader(
        "Upload video (.mp4)",
        type=["mp4"]
    )

    if video_file:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(video_file.read())

        cap = cv2.VideoCapture(tfile.name)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        output_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(
            output_file.name, fourcc, fps, (width, height)
        )

        progress = st.progress(0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        current = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame, conf=0.5)[0]

            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls = model.names[int(box.cls[0])]

                color = (0, 255, 0) if cls == "with_helm" else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    cls,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

            out.write(frame)
            current += 1
            progress.progress(min(current / frame_count, 1.0))

        cap.release()
        out.release()

        st.success("✅ Video berhasil diproses")
        st.video(output_file.name)

# =============================
# ABOUT
# =============================
else:
    st.subheader("ℹ️ Tentang Aplikasi")
    st.markdown(
        """
        Aplikasi ini digunakan untuk mendeteksi penggunaan helm pada pengendara motor
        menggunakan model **YOLOv8**.

        **Fitur Utama:**
        - Deteksi helm menggunakan kamera
        - Deteksi dari gambar (.jpg/.png)
        - Deteksi dari video (.mp4)
        - Visualisasi bounding box

        Aplikasi ini dikembangkan sebagai bagian dari penelitian dan tugas akhir.
        """
    )

