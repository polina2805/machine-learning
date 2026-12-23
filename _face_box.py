import sys, json
import cv2
import numpy as np
import face_detection

img = cv2.imread(sys.argv[1])
detector = face_detection.FaceAlignment(face_detection.LandmarksType._2D, flip_input=False, device="cpu")
res = detector.get_detections_for_batch(np.array([img]))
box = None if res[0] is None else [int(v) for v in res[0]]
print("BOX:" + json.dumps(box))
