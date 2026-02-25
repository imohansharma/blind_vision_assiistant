import streamlit as st
import av
import cv2
import numpy as np
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

st.title("Blind Vision Assistant — Live")

model = YOLO("yolov8n.pt")

class YOLODetector(VideoTransformerBase):
    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")

        results = model(img)

        labels = []
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]
                labels.append(label)

        if labels:
            st.session_state["last"] = ", ".join(set(labels))

        return img

if "last" not in st.session_state:
    st.session_state["last"] = ""

webrtc_streamer(key="blind", video_transformer_factory=YOLODetector)

st.markdown("### Detected:")
st.write(st.session_state["last"])