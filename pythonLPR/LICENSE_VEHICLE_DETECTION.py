import cv2
import os
from ultralytics import YOLO
import easyocr
import re
import csv
from datetime import datetime

def resize_to_fit(img, max_width=900, max_height=700):
    h, w = img.shape[:2]
    scale = min(max_width / w, max_height / h, 1.0)
    if scale < 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img

def clean_license_plate_text(text):
    if not text:
        return ""
    cleaned = re.sub(r"[^A-Z0-9]", "", text.upper())
    corrections = {"O": "0", "I": "1", "L": "1", "S": "5", "Z": "2", "G": "6", "B": "8", "D": "0"}
    corrected = ""
    for i, char in enumerate(cleaned):
        if char in corrections:
            prev_char = cleaned[i - 1] if i > 0 else ""
            next_char = cleaned[i + 1] if i < len(cleaned) - 1 else ""
            if ((prev_char.isdigit() and next_char.isdigit()) or (prev_char.isdigit() and i == len(cleaned) - 1) or (next_char.isdigit() and i == 0)):
                corrected += corrections[char]
            else:
                corrected += char
        else:
            corrected += char
    return corrected

def log_detection(plate_text, vehicle_type, source):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    file_exists = os.path.exists("detections.csv")
    with open("detections.csv", "a", newline="") as csvfile:
        writer = csv.writer(csvfile)
        if not file_exists:
            writer.writerow(["Timestamp", "Plate Number", "Vehicle Type", "Source"])
        writer.writerow([timestamp, plate_text, vehicle_type, source])
def clear_detections_log():
    with open("detections.csv", "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Timestamp", "Plate Number", "Vehicle Type", "Source"])
    print("Detections log cleared.\n")

def detect_and_print(frame, plate_model, vehicle_model, ocr_reader, source):
    annotated = frame.copy()
    # Vehicle detection
    vehicle_results = vehicle_model(frame, verbose=False)
    vehicle_types = []
    for box in vehicle_results[0].boxes.data:
        x1, y1, x2, y2, _, cls = box
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        vehicle_type = 'other vehicles' if int(cls) == 2 else 'car'
        vehicle_types.append(vehicle_type)
        color = (0, 165, 255) if vehicle_type == 'car' else (0, 0, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, vehicle_type, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    if not vehicle_types:
        print("No vehicles detected.")
    else:
        for v in vehicle_types:
            print(f"Vehicle: {v}")
    # Plate detection
    plate_results = plate_model(frame, verbose=False)
    for box in plate_results[0].boxes.data:
        x1, y1, x2, y2, _, _ = box
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        plate_crop = frame[y1:y2, x1:x2]
        if plate_crop.size == 0:
            continue
        results = ocr_reader.readtext(plate_crop, paragraph=False, width_ths=0.7, height_ths=0.7)
        plate_text = None
        for (bbox, text, confidence) in results:
            if confidence > 0.4:
                plate_text = clean_license_plate_text(text)
                if plate_text:
                    print(f"Plate Number: {plate_text}")
                    if vehicle_types:
                        for vtype in vehicle_types:
                            log_detection(plate_text, vtype, source)
                    else:
                        log_detection(plate_text, "No vehicle", source)
        label = f"PLATE NUMBER: {plate_text}" if plate_text else "PLATE NUMBER"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(annotated, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return annotated

def main():
    print("\nWELCOME TO PLATE AND VEHICLE DETECTOR\n")
    plate_model_path = './yoloModel/license_plate_detector.pt'
    vehicle_model_path = './yoloModel/vehicle.pt'
    if not os.path.exists(plate_model_path):
        print(f"Plate model not found: {plate_model_path}")
        return
    if not os.path.exists(vehicle_model_path):
        print(f"Vehicle model not found: {vehicle_model_path}")
        return
    print("Loading models...")
    plate_model = YOLO(plate_model_path)
    vehicle_model = YOLO(vehicle_model_path)
    ocr_reader = easyocr.Reader(['en'], gpu=False)
    print("Models loaded.\n")
    while True:
        print("Select Input:\n")
        print("1. Image")
        print("2. Video")
        print("3. Camera")
        print("4. Clear Detections Log\n")
        choice = input("Enter choice (1/2/3/4): ").strip()
        if choice == '1':
            path = input("Enter image file path: ").strip()
            if not os.path.exists(path):
                print("File not found.")
                continue
            frame = cv2.imread(path)
            if frame is None:
                print("Could not read image.")
                continue
            annotated = detect_and_print(frame, plate_model, vehicle_model, ocr_reader, source="image")
            annotated = resize_to_fit(annotated)
            cv2.namedWindow('Detected Image', cv2.WINDOW_NORMAL)
            cv2.imshow('Detected Image', annotated)
            print("Press any key in the image window to continue...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        elif choice == '2':
            path = input("Enter video file path: ").strip()
            if not os.path.exists(path):
                print("File not found.")
                continue
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                print("Could not open video.")
                continue
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                annotated = detect_and_print(frame, plate_model, vehicle_model, ocr_reader, source="video")
                annotated = resize_to_fit(annotated)
                cv2.namedWindow('Detected Video', cv2.WINDOW_NORMAL)
                cv2.imshow('Detected Video', annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            cap.release()
            cv2.destroyAllWindows()
        elif choice == '3':
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                print("Could not access camera.")
                continue
            print("Press 'q' to quit.")
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                annotated = detect_and_print(frame, plate_model, vehicle_model, ocr_reader, source="camera")
                annotated = resize_to_fit(annotated)
                cv2.namedWindow('Detected Camera', cv2.WINDOW_NORMAL)
                cv2.imshow('Detected Camera', annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            cap.release()
            cv2.destroyAllWindows()
        elif choice == '4':
            clear_detections_log()
            continue
        else:
            print("Invalid choice.")
            continue
        again = input("\nDo you want to detect another? (y/n): ").strip().lower()
        if again != 'y':
            print("DRIVE SAFE!\n ""\n Developers: Cal, Dimas, Garcia, Guevarra,\n Madridano, Parreño, Sandoval, Tanglao, Torres")
            break

if __name__ == "__main__":
    main()