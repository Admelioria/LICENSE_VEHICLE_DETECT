from ultralytics import YOLO
import cv2

model = YOLO('vehicle.pt')  
source = 'lic2.jpg'
results = model(source, save=True, conf= 0.5)  

for r in results:
    im_array = r.plot()  # draw boxes
    cv2.imshow('Detection', im_array)
    cv2.waitKey(0)  
    cv2.destroyAllWindows()
