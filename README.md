# CV Assignment - Player-Ball Interaction Analysis

## Overview
This project analyzes a sports video to dynamically display:
- Left and right leg touches
- Ball rotation (forward/backward)
- Player movement velocity at each touch

The goal is to demonstrate a functional computer vision pipeline for biomechanical analysis in sports.

## Features
1. **Player Detection**: Uses YOLOv8 to detect the person in the video.  
2. **Ball Detection**: Tracks the sports ball in real-time.  
3. **Touch Count**: Identifies left vs. right leg touches using Mediapipe Pose keypoints.  
4. **Ball Rotation**: Estimates rotation direction using optical flow (placeholder if precise computation not available).  
5. **Velocity Estimation**: Tracks player centroid and computes movement velocity per touch.  
6. **Annotated Video Output**: Shows all dynamic overlays for clear visualization.  
