from ultralytics import YOLO

model = YOLO("yolo26n.pt")  # load a pretrained YOLO26n model
results = model("C:/Users/Acer/Desktop/yolo/YOLO-Object-Detection-App/models/dataset-thumbnail.jpg")  # run inference