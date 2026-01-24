from roboflow import Roboflow
rf = Roboflow(api_key="XtWhnDE3SBMGQOataS2a")
project = rf.workspace("maoaii").project("catocam-976ou")
version = project.version(3)
dataset = version.download("yolov12")
