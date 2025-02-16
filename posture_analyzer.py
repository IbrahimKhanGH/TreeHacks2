import cv2
import mediapipe as mp
import numpy as np
from posture_recognizer import PostureRecognizer
import time

class PostureAnalyzer:
    def __init__(self):
        """Initialize the posture analyzer with webcam capture"""
        # Initialize video capture from OBS Virtual Camera
        self.cap = cv2.VideoCapture(0)  # Try 0, 1, or 2 if not found
        self.running = False
        
        # Initialize posture recognizer
        self.recognizer = PostureRecognizer()
        
        print("PostureAnalyzer initialized - looking for OBS Virtual Camera...")
        
    def start(self):
        """Start the analysis loop"""
        print("Starting posture analysis...")
        self.running = True
        start_time = time.time()
        max_duration = 30  # 30 seconds maximum duration
        
        try:
            while self.running:
                # Check if maximum duration exceeded
                if time.time() - start_time > max_duration:
                    print("Maximum analysis duration reached")
                    break
                    
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to grab frame from camera")
                    continue
                    
                # Process frame
                joints, face_landmarks = self.recognizer.process_frame(frame)
                
                # Get posture analysis
                posture = self.recognizer.recognize_posture()
                
                # Draw debug visualization
                debug_frame = self.recognizer.draw_debug(frame)
                
                # Add posture text to frame - update wording to be more positive
                cv2.putText(
                    debug_frame,
                    f"Facing: {posture.replace('away', 'towards')}",  # Replace negative wording
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )
                
                # Show the frame
                cv2.imshow('Posture Analysis', debug_frame)
                
                # Break loop on 'q' press
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        except Exception as e:
            print(f"Analysis error: {e}")
        finally:
            self.stop()
            
    def stop(self):
        """Stop the analysis and clean up"""
        self.running = False
        self.cap.release()
        cv2.destroyAllWindows()

def main():
    """Test function"""
    analyzer = PostureAnalyzer()
    analyzer.start()

if __name__ == "__main__":
    main() 