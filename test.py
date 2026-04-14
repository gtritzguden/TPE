import cv2
import pyrealsense2 as rs
import numpy as np
import mediapipe as mp


pipeline = rs.pipeline() #init du pipeline de capture
config = rs.config() #init de la config (frames, res,...)

config.enable_stream(rs.stream.color,640,480,rs.format.bgr8,30)

pipeline.start(config) #démarage du pipeline de capture

try : 
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame() #format mémoire intel
        
        frame = np.asanyarray(color_frame.get_data())#transformation en matrice interprétable par opencv
        frame = cv2.flip(frame,1) #enlève l'effet miroir
        
        cv2.imshow("RealSense Frame",frame)
        
        if cv2.waitKey(1)==ord('q'):
            break
finally :
    pipeline.stop()
    cv2.destroyAllWindows()