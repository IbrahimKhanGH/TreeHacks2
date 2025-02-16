import cv2
import numpy as np
import os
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
import pyvirtualcam

class ScreenCapture:
    """
    Captures and processes screen content for computer vision analysis.
    Specifically designed to capture the left portion of the screen where
    video call participants typically appear.
    """
    
    def __init__(self, width=1280, height=720, fps=30.0):
        """
        Initialize screen capture parameters.
        
        Args:
            width (int): Target width of capture
            height (int): Target height of capture
            fps (float): Frames per second for capture
        """
        self.width = width
        self.height = height
        self.fps = fps
        self.running = False
        self.cam = None

        # Crop parameters as percentages of screen
        self.CROP_TOP = 0.16      # Start 16% from top
        self.CROP_BOTTOM = 0.96   # End at 96% from top
        self.CROP_LEFT = 0.02     # Start 2% from left
        self.CROP_RIGHT = 0.33    # End at 33% from left
        
        # Output dimensions for preview
        self.PREVIEW_WIDTH = 600
        self.PREVIEW_HEIGHT = 1080
        
        print("ScreenCapture initialized with dimensions:", width, "x", height)

    def capture_frame(self):
        """
        Captures and processes a single frame from the screen.
        
        Returns:
            numpy.ndarray: Processed frame ready for analysis, or None if capture fails
        """
        try:
            # Capture full screen
            print("Attempting to capture screen...")
            screenshot = CGWindowListCreateImage(
                CGRectNull,
                kCGWindowListOptionOnScreenOnly,
                kCGNullWindowID,
                kCGWindowImageDefault
            )
            
            if screenshot is None:
                print("Failed to capture screen - screenshot is None")
                return None
                
            print("Screen captured successfully")
            
            # Convert to numpy array
            width = int(CGImageGetWidth(screenshot))
            height = int(CGImageGetHeight(screenshot))
            bytes_per_row = int(CGImageGetBytesPerRow(screenshot))
            bytes_per_pixel = 4
            
            data_provider = CGImageGetDataProvider(screenshot)
            data = CGDataProviderCopyData(data_provider)
            
            if data is None:
                print("Failed to get image data")
                return None
                
            # Process image data
            data = np.frombuffer(data, dtype=np.uint8)
            data = data.reshape(height, bytes_per_row // bytes_per_pixel, bytes_per_pixel)
            frame = cv2.cvtColor(data[:, :width], cv2.COLOR_RGBA2RGB)
            
            # Calculate crop dimensions
            height_margin_top = int(height * self.CROP_TOP)
            height_margin_bottom = int(height * self.CROP_BOTTOM)
            left_start = int(width * self.CROP_LEFT)
            left_end = int(width * self.CROP_RIGHT)
            
            # Crop frame
            left_frame = frame[height_margin_top:height_margin_bottom, left_start:left_end]
            
            # Resize for preview
            output_frame = cv2.resize(left_frame, (self.PREVIEW_WIDTH, self.PREVIEW_HEIGHT))
            print("Frame processed successfully")
            
            return output_frame
            
        except Exception as e:
            print(f"Detailed capture error: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def start(self):
        """Starts continuous frame capture and streams to virtual camera"""
        print("Starting screen capture...")
        self.running = True
        
        try:
            # Initialize virtual camera
            with pyvirtualcam.Camera(width=self.PREVIEW_WIDTH, 
                                   height=self.PREVIEW_HEIGHT, 
                                   fps=20) as cam:
                print(f'Virtual camera created: {cam.device}')
                
                while self.running:
                    frame = self.capture_frame()
                    if frame is not None:
                        # Convert to RGB format required by pyvirtualcam
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        cam.send(frame_rgb)
                        cam.sleep_until_next_frame()
                        
                        # Optional preview window
                        cv2.imshow('Screen Capture Preview', frame)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
                    
        except KeyboardInterrupt:
            print("\nCapture stopped by user")
        finally:
            cv2.destroyAllWindows()

    def stop(self):
        """Stops the screen capture process"""
        self.running = False
        cv2.destroyAllWindows()

def main():
    """Main entry point for testing screen capture"""
    print("Testing screen capture...")
    capture = ScreenCapture()
    capture.start()

if __name__ == "__main__":
    main() 