import cv2
import numpy as np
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

class ScreenCapture:
    def __init__(self, width=1280, height=720, fps=30.0):
        self.width = width
        self.height = height
        self.fps = fps
        self.running = False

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
            frame = cv2.cvtColor(data[:, :width], cv2.COLOR_RGBA2RGB)
            
            # Adjusted crop parameters
            height_margin_top = int(height * 0.16)     # Start 25% from top
            height_margin_bottom = int(height * 0.96)   # End at 75% height
            left_start = int(width * 0.02)             # Start almost at left edge
            left_end = int(width * 0.33)               # Take only 20% of width
            
            # Crop the frame with new dimensions
            left_frame = frame[height_margin_top:height_margin_bottom, left_start:left_end]
            
            # Resize to a larger preview size
            output_frame = cv2.resize(left_frame, (600, 1080))  # Made preview window bigger
            
            return output_frame
            
        except Exception as e:
            print(f"Frame capture error: {e}")
            return None

    def start(self):
        print("Starting screen capture...")
        self.running = True
        
        try:
            while self.running:
                frame = self.capture_frame()
                if frame is not None:
                    # Show preview window
                    cv2.imshow('Screen Capture', frame)
                    
                    # Press 'q' to quit
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                    
        except KeyboardInterrupt:
            print("\nCapture stopped by user")
        finally:
            cv2.destroyAllWindows()

def main():
    capture = ScreenCapture()
    capture.start()

if __name__ == "__main__":
    main() 