import mediapipe as mp
import numpy as np
import cv2

class PostureRecognizer:
    def __init__(self):
        # Initialize pose detection
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.3,  # Lower threshold for demo
            min_tracking_confidence=0.3
        )
        
        # Initialize face detection
        self.mp_face = mp.solutions.face_mesh
        self.face_mesh = self.mp_face.FaceMesh(
            max_num_faces=1,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )
        
        self.joints = {}
        self.face_landmarks = None
        self.engagement_history = []  # Track last few scores
        
    def process_frame(self, frame):
        """Process frame for both pose and face"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process pose
        pose_results = self.pose.process(rgb_frame)
        face_results = self.face_mesh.process(rgb_frame)
        
        # Handle pose results
        if pose_results.pose_landmarks:
            self.joints = {}
            for idx, landmark in enumerate(pose_results.pose_landmarks.landmark):
                joint_name = self.mp_pose.PoseLandmark(idx).name
                self.joints[joint_name] = {
                    'x': landmark.x,
                    'y': landmark.y,
                    'z': landmark.z,
                    'visibility': landmark.visibility
                }
        
        # Handle face results
        self.face_landmarks = face_results.multi_face_landmarks[0] if face_results.multi_face_landmarks else None
        
        return self.joints, self.face_landmarks
    
    def calculate_face_direction(self):
        """Calculate if face is turned away"""
        if not self.face_landmarks:
            return False
            
        # Get nose and ear landmarks
        nose = self.face_landmarks.landmark[4]  # Nose tip
        left_ear = self.face_landmarks.landmark[234]  # Left ear
        right_ear = self.face_landmarks.landmark[454]  # Right ear
        
        # Calculate ear difference (indicates head turn)
        ear_diff = abs(left_ear.x - right_ear.x)
        
        # If one ear is much more visible than the other, head is turned
        return ear_diff > 0.15
    
    def calculate_torso_angle(self):
        """Calculate angle of torso relative to camera"""
        try:
            left_shoulder = self.joints['LEFT_SHOULDER']
            right_shoulder = self.joints['RIGHT_SHOULDER']
            
            # Calculate shoulder width as seen by camera
            shoulder_width = abs(right_shoulder['x'] - left_shoulder['x'])
            
            # Convert to angle (rough approximation)
            # When facing camera directly, shoulder width is maximum
            # As person turns, apparent width decreases
            angle = np.arccos(shoulder_width / 0.3) * 180 / np.pi  # 0.3 is approx max shoulder width
            return angle
        except:
            return 0
    
    def recognize_posture(self):
        """Recognize posture and face direction"""
        try:
            # Calculate measurements
            torso_angle = self.calculate_torso_angle()
            shoulder_width = abs(self.joints['RIGHT_SHOULDER']['x'] - self.joints['LEFT_SHOULDER']['x'])
            face_turned = self.calculate_face_direction()
            
            # 1. Check if person is turned away (body or face)
            if torso_angle > 30 or face_turned:
                return "Uninterested (Facing Away)"
            
            # 2. Check engagement level
            if shoulder_width < 0.2:  # Person is far from camera
                return "Too Far (Move Closer)"
            
            return "Engaged"
            
        except KeyError:
            return "Insufficient Data"
    
    def draw_debug(self, frame):
        """Draw debug information on frame"""
        # Draw pose landmarks
        if self.joints:
            for joint in self.joints.values():
                x = int(joint['x'] * frame.shape[1])
                y = int(joint['y'] * frame.shape[0])
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
        
        # Draw face landmarks
        if self.face_landmarks:
            for landmark in self.face_landmarks.landmark:
                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])
                cv2.circle(frame, (x, y), 1, (0, 0, 255), -1)
        
        return frame 
    
    def get_engagement_score(self) -> float:
        """Calculate a simple engagement score (0-1)"""
        try:
            score = 1.0  # Start with perfect score
            
            # Simple checks that reduce score
            if not self.face_landmarks:
                score *= 0.5  # Face not visible
            
            if not self.joints:
                score *= 0.5  # Body not visible
            
            # Add some noise for demo purposes
            import random
            score *= random.uniform(0.8, 1.0)
            
            # Smooth score with history
            self.engagement_history.append(score)
            self.engagement_history = self.engagement_history[-5:]  # Keep last 5 scores
            return sum(self.engagement_history) / len(self.engagement_history)
            
        except Exception as e:
            print(f"Error calculating engagement: {e}")
            return 0.5  # Default to neutral
    
    def get_engagement_state(self) -> str:
        """Get a human-readable engagement state"""
        score = self.get_engagement_score()
        
        if score > 0.8:
            return "Highly Engaged"
        elif score > 0.6:
            return "Engaged"
        elif score > 0.4:
            return "Neutral"
        else:
            return "Low Engagement" 