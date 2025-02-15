import cv2
import numpy as np
import time
from Quartz import (
    CGWindowListCreateImage,
    CGRectNull,
    kCGWindowListOptionOnScreenOnly,
    kCGNullWindowID,
    kCGWindowImageDefault,
    CGImageGetWidth,
    CGImageGetHeight,
    CGImageGetDataProvider,
    CGDataProviderCopyData,
    CGImageGetBytesPerRow
)

class ScreenRecorder:
    def __init__(self, output_file='output.mp4', fps=30.0):
        self.output_file = output_file
        self.fps = fps
        self.recording = False
        self.writer = None

    def capture_frame(self):
        try:
            # Capture full screen
            screenshot = CGWindowListCreateImage(
                CGRectNull,
                kCGWindowListOptionOnScreenOnly,
                kCGNullWindowID,
                kCGWindowImageDefault
            )
            
            if screenshot is None:
                return None
                
            # Convert to numpy array
            width = int(CGImageGetWidth(screenshot))
            height = int(CGImageGetHeight(screenshot))
            bytes_per_row = int(CGImageGetBytesPerRow(screenshot))
            bytes_per_pixel = 4
            
            data_provider = CGImageGetDataProvider(screenshot)
            data = CGDataProviderCopyData(data_provider)
            
            if data is None:
                return None
                
            data = np.frombuffer(data, dtype=np.uint8)
            data = data.reshape(height, bytes_per_row // bytes_per_pixel, bytes_per_pixel)
            data = data[:, :width]
            
            # Convert from RGBA to RGB
            frame = cv2.cvtColor(data, cv2.COLOR_RGBA2RGB)
            
            # Calculate crop dimensions for left side of screen
            start_x = int(width * 0.02)    # Start 2% from left
            end_x = int(width * 0.35)      # Capture 35% of width
            top_margin = int(height * 0.15) # Start 15% from top
            bottom_margin = int(height * 0.02) # 2% from bottom
            
            # Crop the frame
            frame = frame[top_margin:height-bottom_margin, start_x:end_x]
            
            return frame
            
        except Exception as e:
            print(f"Frame capture error: {e}")
            return None

    def start_recording(self):
        print("Starting screen recording...")
        self.recording = True
        
        # Get first frame to setup video writer
        first_frame = self.capture_frame()
        if first_frame is None:
            print("Failed to capture initial frame")
            return
            
        height, width = first_frame.shape[:2]
        self.writer = cv2.VideoWriter(
            self.output_file,
            cv2.VideoWriter_fourcc(*'mp4v'),
            self.fps,
            (width, height)
        )
        
        try:
            while self.recording:
                frame = self.capture_frame()
                if frame is not None:
                    self.writer.write(frame)
                time.sleep(1/self.fps)  # Control frame rate
                
        except KeyboardInterrupt:
            print("\nRecording stopped by user")
        finally:
            self.stop_recording()

    def stop_recording(self):
        self.recording = False
        if self.writer:
            self.writer.release()
        print("Recording saved to", self.output_file)

def main():
    recorder = ScreenRecorder(output_file='screen_recording.mp4', fps=30.0)
    try:
        recorder.start_recording()
    except KeyboardInterrupt:
        print("\nStopping recording...")
    finally:
        recorder.stop_recording()

if __name__ == "__main__":
    main() 