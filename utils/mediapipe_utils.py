import cv2
import numpy as np
import os
import time
import urllib.request

class HandDetector:
    def __init__(self, max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7):
        """
        Initializes the HandDetector, automatically falling back to MediaPipe Tasks API
        on Python 3.12+ if legacy solutions are missing.
        """
        self.use_legacy = True
        
        # Try legacy solutions import first
        try:
            import mediapipe.solutions.hands as mp_hands
            import mediapipe.solutions.drawing_utils as mp_drawing_utils
            import mediapipe.solutions.drawing_styles as mp_drawing_styles
            
            self.mp_hands = mp_hands
            self.hands = mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                model_complexity=1,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
            self.mp_draw = mp_drawing_utils
            self.mp_drawing_styles = mp_drawing_styles
            self.has_drawing = True
            self.use_legacy = True
            print("MediaPipe: Loaded legacy Solutions API successfully.")
            
        except (ImportError, AttributeError):
            # Fallback to MediaPipe Tasks API (Python 3.12+)
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            
            self.use_legacy = False
            
            # Setup model folder and path
            model_dir = "model"
            os.makedirs(model_dir, exist_ok=True)
            model_path = os.path.join(model_dir, "hand_landmarker.task")
            
            # Automatically download hand_landmarker.task if missing
            if not os.path.exists(model_path):
                print(f"MediaPipe: Downloading hand_landmarker.task to {model_path}...")
                url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
                urllib.request.urlretrieve(url, model_path)
                print("MediaPipe: Download complete!")
                
            base_options = python.BaseOptions(model_asset_path=model_path)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_tracking_confidence
            )
            self.detector = vision.HandLandmarker.create_from_options(options)
            print("MediaPipe: Loaded modern Tasks API successfully.")

    def process_frame(self, frame_bgr):
        """
        Runs inference on the frame and returns raw result object.
        """
        if self.use_legacy:
            img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            return self.hands.process(img_rgb)
        else:
            import mediapipe as mp
            img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            # Timestamp in milliseconds
            timestamp_ms = int(time.time() * 1000)
            return self.detector.detect_for_video(mp_image, timestamp_ms)

    def draw_landmarks(self, frame_bgr, landmark_list):
        """
        Draws hand landmarks and skeleton connections on the frame.
        """
        # If legacy and we have drawing styles
        if self.use_legacy:
            try:
                # In legacy mode, landmark_list is the NormalizedLandmarkList protobuf object
                self.mp_draw.draw_landmarks(
                    frame_bgr,
                    landmark_list,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )
                return frame_bgr
            except Exception:
                pass # Fall back to custom drawing below
                
        # Custom skeleton drawer (runs in Tasks mode or fallback)
        h, w, c = frame_bgr.shape
        landmark_coords = list(landmark_list)
        
        # Define connection pairs
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),      # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),      # Index
            (5, 9), (9, 10), (10, 11), (11, 12),  # Middle
            (9, 13), (13, 14), (14, 15), (15, 16),# Ring
            (13, 17), (0, 17), (17, 18), (18, 19), (19, 20) # Pinky
        ]
        
        # Draw skeleton lines (indigo color)
        for conn in connections:
            if conn[0] < len(landmark_coords) and conn[1] < len(landmark_coords):
                lm1 = landmark_coords[conn[0]]
                lm2 = landmark_coords[conn[1]]
                pt1 = (int(lm1.x * w), int(lm1.y * h))
                pt2 = (int(lm2.x * w), int(lm2.y * h))
                cv2.line(frame_bgr, pt1, pt2, (241, 102, 99), 2)
                
        # Draw joints (yellow/cyan color)
        for lm in landmark_coords:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame_bgr, (cx, cy), 5, (0, 255, 255), -1)
            
        return frame_bgr

    def detect_hand(self, frame_bgr):
        """
        Processes the frame, draws landmarks, and returns the landmark list of the first hand
        and the annotated frame.
        """
        results = self.process_frame(frame_bgr)
        
        if self.use_legacy:
            if results and results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                annotated_frame = self.draw_landmarks(frame_bgr, hand_landmarks)
                return hand_landmarks.landmark, annotated_frame
            return None, frame_bgr
        else:
            if results and results.hand_landmarks:
                hand_landmarks = results.hand_landmarks[0]
                annotated_frame = self.draw_landmarks(frame_bgr, hand_landmarks)
                return hand_landmarks, annotated_frame
            return None, frame_bgr

    def extract_landmarks(self, landmark_list):
        """
        Extracts 63 coordinate values relative to the wrist (first landmark).
        """
        features = []
        wrist = landmark_list[0]
        for lm in landmark_list:
            features.append(lm.x - wrist.x)
            features.append(lm.y - wrist.y)
            features.append(lm.z - wrist.z)
        return features
