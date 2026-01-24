from ultralytics import YOLO

model = YOLO('yolo11n.pt')

image_path = '/Users/aurelien/Desktop/frame_2026-02-23T07:29:31_test.jpg'
results = model.predict(source=image_path, conf=0.01, classes=[15])
for r in results:
    print(r.boxes.conf)
