import cv2
import numpy as np
from collections import deque
from ultralytics import YOLO

try:
    import mediapipe as mp
    mp_pose = mp.solutions.pose
    POSE_OK = True
except:
    POSE_OK = False
    mp_pose = None

def center_of(box):
    x1,y1,x2,y2 = box
    return int((x1+x2)/2), int((y1+y2)/2)

def clip_box(box, W, H):
    x1,y1,x2,y2 = box
    return [max(0,x1), max(0,y1), min(W-1,x2), min(H-1,y2)]

class VelocityEstimator:
    def __init__(self,maxlen=20):
        self.points=deque(maxlen=maxlen)
        self.fps=30.0
    def set_fps(self,fps):
        if fps>0:self.fps=fps
    def update(self,p):
        self.points.append(p)
    def speed_px_per_s(self):
        if len(self.points)<2:return 0.0
        (x1,y1),(x2,y2)=self.points[0],self.points[-1]
        dist=((x2-x1)**2+(y2-y1)**2)**0.5
        frames=len(self.points)-1
        return (dist/frames)*self.fps

class TouchCounter:
    def __init__(self,dist_thresh_px=45,cooldown_frames=10):
        self.dist_thresh=dist_thresh_px
        self.cooldown=cooldown_frames
        self.right_count=0
        self.left_count=0
        self.right_cool=0
        self.left_cool=0
    def step(self):
        self.right_cool=max(0,self.right_cool-1)
        self.left_cool=max(0,self.left_cool-1)
    def update(self,ball_c,left_ankle,right_ankle):
        if ball_c is None or (left_ankle is None and right_ankle is None): return
        if right_ankle is not None and self.right_cool==0:
            dr=((ball_c[0]-right_ankle[0])**2+(ball_c[1]-right_ankle[1])**2)**0.5
            if dr<self.dist_thresh:
                self.right_count+=1
                self.right_cool=self.cooldown
        if left_ankle is not None and self.left_cool==0:
            dl=((ball_c[0]-left_ankle[0])**2+(ball_c[1]-left_ankle[1])**2)**0.5
            if dl<self.dist_thresh:
                self.left_count+=1
                self.left_cool=self.cooldown

class RotationEstimator:
    def __init__(self):
        self.prev_gray_roi=None
        self.direction="Unknown"
    def reset(self):
        self.prev_gray_roi=None
        self.direction="Unknown"
    def update(self,frame,ball_box):
        if ball_box is None:
            self.reset()
            return self.direction
        x1,y1,x2,y2=map(int,ball_box)
        roi=frame[y1:y2,x1:x2]
        if roi.size==0:
            self.reset()
            return self.direction
        gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
        if self.prev_gray_roi is None or self.prev_gray_roi.shape!=gray.shape:
            self.prev_gray_roi=gray
            return self.direction
        flow=cv2.calcOpticalFlowFarneback(self.prev_gray_roi,gray,None,0.5,3,15,3,5,1.2,0)
        fx,fy=flow[...,0],flow[...,1]
        h=gray.shape[0]
        if h<4:
            self.prev_gray_roi=gray
            return self.direction
        top_fy=np.mean(fy[:h//2,:])
        bot_fy=np.mean(fy[h//2:,:])
        thr=0.05
        if top_fy<-thr and bot_fy>thr:
            self.direction="Forward"
        elif top_fy>thr and bot_fy<-thr:
            self.direction="Backward"
        else:
            self.direction="Unknown"
        self.prev_gray_roi=gray
        return self.direction

def main(video_path="demo_video.mp4", save_path="output.mp4"):
    cap=cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error opening video"); return
    W=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS=cap.get(cv2.CAP_PROP_FPS) or 30.0
    fourcc=cv2.VideoWriter_fourcc(*'mp4v')
    out=cv2.VideoWriter(save_path,fourcc,FPS,(W,H))
    model=YOLO("yolov8n.pt")
    pose=None
    if POSE_OK:
        pose=mp_pose.Pose(static_image_mode=False,model_complexity=1,enable_segmentation=False,min_detection_confidence=0.5,min_tracking_confidence=0.5)
    vel=VelocityEstimator(); vel.set_fps(FPS)
    touch=TouchCounter(dist_thresh_px=max(30,int(min(W,H)*0.03)),cooldown_frames=8)
    rot=RotationEstimator()
    last_person_box=None; last_ball_box=None
    while True:
        ret,frame=cap.read()
        if not ret: break
        results=model(frame,verbose=False)
        person_box=None; ball_box=None
        for r in results:
            for b in r.boxes:
                cls=int(b.cls[0]); label=model.names[cls]; conf=float(b.conf[0])
                if conf<0.35: continue
                x1,y1,x2,y2=b.xyxy[0].cpu().int().tolist()
                if label=="person":
                    if person_box is None: person_box=[x1,y1,x2,y2]
                    else:
                        area_old=(person_box[2]-person_box[0])*(person_box[3]-person_box[1])
                        area_new=(x2-x1)*(y2-y1)
                        if area_new>area_old: person_box=[x1,y1,x2,y2]
                elif label=="sports ball":
                    ball_box=[x1,y1,x2,y2]
        if person_box is None and last_person_box is not None: person_box=last_person_box
        if ball_box is None and last_ball_box is not None: ball_box=last_ball_box
        if person_box is not None: person_box=clip_box(person_box,W,H); last_person_box=person_box
        if ball_box is not None: ball_box=clip_box(ball_box,W,H); last_ball_box=ball_box
        left_ankle=None; right_ankle=None
        if POSE_OK and pose is not None:
            pose_frame=frame; offset=(0,0)
            if person_box is not None:
                x1,y1,x2,y2=person_box
                pose_frame=frame[y1:y2,x1:x2]
                offset=(x1,y1)
            rgb=cv2.cvtColor(pose_frame,cv2.COLOR_BGR2RGB)
            res=pose.process(rgb)
            if res and res.pose_landmarks:
                lm=res.pose_landmarks.landmark
                L_ANKLE=27; R_ANKLE=28
                def lm_to_xy(id_):
                    px=int(lm[id_].x*pose_frame.shape[1])+offset[0]
                    py=int(lm[id_].y*pose_frame.shape[0])+offset[1]
                    vis=lm[id_].visibility
                    if 0<=px<W and 0<=py<H and vis>0.5: return (px,py)
                    return None
                left_ankle=lm_to_xy(L_ANKLE)
                right_ankle=lm_to_xy(R_ANKLE)
        touch.step()
        ball_center=None
        if ball_box is not None:
            bx1,by1,bx2,by2=ball_box
            ball_center=(int((bx1+bx2)/2),int((by1+by2)/2))
        touch.update(ball_center,left_ankle,right_ankle)
        player_speed=0.0
        if person_box is not None:
            pc=center_of(person_box)
            vel.update(pc)
            player_speed=vel.speed_px_per_s()
        rotation_dir=rot.update(frame,ball_box)
        canvas=frame.copy()
        if person_box is not None:
            x1,y1,x2,y2=map(int,person_box)
            cv2.rectangle(canvas,(x1,y1),(x2,y2),(0,255,0),2)
            cv2.putText(canvas,"Player",(x1,y1-8),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
        if ball_box is not None:
            x1,y1,x2,y2=map(int,ball_box)
            cv2.rectangle(canvas,(x1,y1),(x2,y2),(255,200,0),2)
            cv2.putText(canvas,"Ball",(x1,y1-8),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,200,0),2)
        if left_ankle is not None:
            cv2.circle(canvas,left_ankle,6,(0,140,255),-1)
        if right_ankle is not None:
            cv2.circle(canvas,right_ankle,6,(255,50,50),-1)
        hud_y=28
        cv2.putText(canvas,f"Right Touches: {touch.right_count}",(15,hud_y),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,50,50),2)
        cv2.putText(canvas,f"Left Touches:  {touch.left_count}",(15,hud_y+30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,140,255),2)
        cv2.putText(canvas,f"Ball Rotation: {rotation_dir}",(15,hud_y+60),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,200,0),2)
        cv2.putText(canvas,f"Player Velocity: {player_speed:.1f} px/s",(15,hud_y+90),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)
        if ball_center is not None:
            cv2.circle(canvas,ball_center,6,(255,200,0),-1)
        cv2.imshow("Annotated",canvas)
        out.write(canvas)
        if cv2.waitKey(1)&0xFF==ord('q'): break
    cap.release(); out.release(); cv2.destroyAllWindows()
    if pose is not None: pose.close()
    print("[DONE] Saved annotated video to:",save_path)
    print(f"[SUMMARY] Right touches: {touch.right_count} | Left touches: {touch.left_count}")

if __name__=="__main__":
    main("demo_video.mp4","output.mp4")
