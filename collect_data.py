import cv2
import os
import csv
import time
from utils.mediapipe_utils import HandDetector

# List of signs to collect
CLASSES = ["Hello", "Yes", "No", "Thanks", "Help"]
SAMPLES_PER_CLASS = 100
DATASET_PATH = "data/dataset.csv"

def main():
    # Ensure data directory exists
    os.makedirs("data", exist_ok=True)
    
    # Initialize MediaPipe Hand Detector
    detector = HandDetector(max_num_hands=1, min_detection_confidence=0.7)
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
        
    print("--------------------------------------------------")
    # Write CSV header if file doesn't exist
    if not os.path.exists(DATASET_PATH):
        header = ["label"]
        for i in range(21):
            header.extend([f"x_{i}", f"y_{i}", f"z_{i}"])
        with open(DATASET_PATH, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
        print(f"Created new dataset file: {DATASET_PATH}")
    else:
        print(f"Appending to existing dataset: {DATASET_PATH}")
    print("--------------------------------------------------")
    
    print("Instructions:")
    print("1. Stand by and prepare your hand gesture for each sign.")
    print("2. Press 's' to start a 3-second countdown before recording.")
    print("3. Hold your sign in front of the camera. The script will record 100 samples.")
    print("4. Press 'q' at any time to quit.")
    print("--------------------------------------------------")

    for label in CLASSES:
        count = 0
        state = "WAITING"  # WAITING, COUNTDOWN, COLLECTING
        countdown_start = 0
        countdown_sec = 3
        
        while count < SAMPLES_PER_CLASS:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame.")
                break
                
            # Flip frame horizontally for a mirror effect
            frame = cv2.flip(frame, 1)
            h, w, c = frame.shape
            
            # Draw baseline info
            cv2.putText(
                frame, 
                f"Sign: {label}", 
                (20, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, 
                (0, 255, 0), 
                2, 
                cv2.LINE_AA
            )
            
            if state == "WAITING":
                cv2.putText(
                    frame, 
                    "Press 's' to START collecting", 
                    (20, 100), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.8, 
                    (0, 255, 255), 
                    2, 
                    cv2.LINE_AA
                )
                cv2.putText(
                    frame, 
                    "Press 'q' to QUIT", 
                    (20, 140), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.6, 
                    (0, 0, 255), 
                    1, 
                    cv2.LINE_AA
                )
                
            elif state == "COUNTDOWN":
                elapsed = time.time() - countdown_start
                remaining = countdown_sec - int(elapsed)
                if remaining > 0:
                    cv2.putText(
                        frame, 
                        f"Starting in: {remaining}", 
                        (20, 100), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        1.5, 
                        (0, 165, 255), 
                        3, 
                        cv2.LINE_AA
                    )
                else:
                    state = "COLLECTING"
                    
            elif state == "COLLECTING":
                # Process the frame for hands
                landmarks, frame = detector.detect_hand(frame)
                
                if landmarks:
                    # Extract relative landmarks (63 features)
                    features = detector.extract_landmarks(landmarks)
                    
                    # Write to dataset file
                    with open(DATASET_PATH, mode="a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([label] + features)
                        
                    count += 1
                    cv2.putText(
                        frame, 
                        f"Sample: {count} / {SAMPLES_PER_CLASS}", 
                        (20, 100), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.8, 
                        (255, 255, 0), 
                        2, 
                        cv2.LINE_AA
                    )
                else:
                    cv2.putText(
                        frame, 
                        "No Hand Detected! Keep hand in view.", 
                        (20, 100), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.7, 
                        (0, 0, 255), 
                        2, 
                        cv2.LINE_AA
                    )
            
            # Show display
            cv2.imshow("hastAI Data Collection", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("Data collection terminated by user.")
                cap.release()
                cv2.destroyAllWindows()
                return
            elif key == ord("s") and state == "WAITING":
                state = "COUNTDOWN"
                countdown_start = time.time()
                
        print(f"Successfully collected {SAMPLES_PER_CLASS} samples for sign '{label}'")
        
    print("--------------------------------------------------")
    print("Data collection complete for all signs!")
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
