
import streamlit as st
import cv2
import time
from datetime import datetime

from src.hand_detection import HandDetector
from src.gesture_recognition import GestureRecognizer
from src.computer_control import ComputerController


st.set_page_config(
    page_title="AI Hand Gesture Recognition",
    page_icon="✋",
    layout="wide"
)

st.title("AI Hand Gesture Recognition System")
st.caption("Real-Time Computer Vision and Human-Computer Interaction")

# Session state
if "running" not in st.session_state:
    st.session_state.running = False

if "history" not in st.session_state:
    st.session_state.history = []

if "count" not in st.session_state:
    st.session_state.count = 0


# Sidebar
st.sidebar.title("Control Panel")

if st.sidebar.button("Start Camera"):
    st.session_state.running = True

if st.sidebar.button("Stop Camera"):
    st.session_state.running = False

st.sidebar.info("Press Stop Camera to stop detection.")

# Dashboard columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("Live Camera")
    camera_placeholder = st.empty()

with col2:
    st.subheader("Recognition Results")
    gesture_placeholder = st.empty()
    action_placeholder = st.empty()
    count_placeholder = st.empty()

history_placeholder = st.empty()


if st.session_state.running:

    camera = cv2.VideoCapture(0)

    detector = HandDetector()
    recognizer = GestureRecognizer()
    controller = ComputerController()

    last_gesture = None
    last_record_time = 0

    try:

        while st.session_state.running:

            success, frame = camera.read()

            if not success:
                st.error("Camera not available")
                break

            frame = cv2.flip(frame, 1)

            frame = detector.detect_hands(frame)

            gesture = "No Hand Detected"
            action = "Waiting for gesture"

            if detector.results.multi_hand_landmarks:

                landmarks = detector.results.multi_hand_landmarks[0]

                gesture = recognizer.recognize_gesture(landmarks)

                action = controller.perform_action(gesture)

                if gesture != last_gesture:
                    st.session_state.count += 1
                    last_gesture = gesture

                    st.session_state.history.insert(
                        0,
                        {
                            "Gesture": gesture,
                            "Time": datetime.now().strftime("%H:%M:%S")
                        }
                    )

                    st.session_state.history = (
                        st.session_state.history[:10]
                    )

            else:
                last_gesture = None

            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            camera_placeholder.image(
                rgb_frame,
                channels="RGB",
                use_container_width=True
            )

            gesture_placeholder.metric(
                "Detected Gesture",
                gesture
            )

            action_placeholder.metric(
                "Computer Action",
                action
            )

            count_placeholder.metric(
                "Gesture Count",
                st.session_state.count
            )

            history_placeholder.subheader("Recent Gesture History")
            history_placeholder.dataframe(
                st.session_state.history,
                use_container_width=True
            )

            time.sleep(0.03)

    finally:
        camera.release()
        cv2.destroyAllWindows()

else:

    st.info("Camera is stopped. Click Start Camera to begin.")
