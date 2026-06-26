import json

from flask import Flask, request, Response, render_template_string
from flask_cors import CORS
import cv2
import tempfile
from ultralytics import YOLO
import numpy as np
from datetime import datetime
import time
import random

# 全局模型变量
model = YOLO('model/fire.pt')
model_che = YOLO("model/cheyang.pt")
model_peo = YOLO("model/people.pt")
model_road = YOLO("model/road.pt")
model_fall = YOLO("model/fall.pt")


app = Flask(__name__,static_folder='img', static_url_path='/img')
CORS(app)

################火焰识别

# 火焰识别与画框
def detect_fire(frame):
    global model
    results = model(frame,device='cuda:0')
    for result in results:
        frame = result.plot()  # 直接用ultralytics的画框方法
    return frame

def generate_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        # 火焰识别处理
        frame = detect_fire(frame)
        # 编码为JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    cap.release()


@app.route('/detect_fire')
def detect_fire_video():
    # if 'video' not in request.files:
    #     return '未上传视频文件', 400
    # video_file = request.files['video']
    # if video_file.filename == '':
    #     return '未选择文件', 400
    # with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp:
    #     video_file.save(temp.name)
    video_path = "fire.mp4"
    return Response(generate_frames(video_path),
                        mimetype='multipart/x-mixed-replace; boundary=frame')


#################################车辆识别

def detect_frame_che(frame):
    global model_che
    results = model_peo(frame,conf=0.25,device='cuda:0')
    for result in results:
        frame = result.plot()  # 直接用ultralytics的画框方法
    return frame

def generate_frames_che(video_path):
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        result_frame = detect_frame_che(frame)
        _, buffer = cv2.imencode('.jpg', result_frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    cap.release()

@app.route('/detect_video_che')
def detect_video_che():
    # if 'video' not in request.files:
    #     return "No video uploaded", 400
    # video_file = request.files['video']
    # with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp:
    #     video_file.save(temp.name)
    video_path = "cheliu.mp4"
    return Response(generate_frames_che(video_path),
                        mimetype='multipart/x-mixed-replace; boundary=frame')

##############人体检测

def detect_frame_peo(frame):
    # 用YOLO模型推理，返回带框的帧
    results = model_peo(frame,device='cuda:0')
    result = results[0]
    result_frame = result.plot()  # 绘制检测框
    return result_frame

def generate_frames_peo(video_path):
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        result_frame = detect_frame_peo(frame)
        _, buffer = cv2.imencode('.jpg', result_frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    cap.release()

@app.route('/detect_video_peo')
def detect_video_peo():
    # if 'video' not in request.files:
    #     return "No video uploaded", 400
    # video_file = request.files['video']
    # with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp:
    #     video_file.save(temp.name)
    video_path = "people.mp4"
    return Response(generate_frames_peo(video_path),
                        mimetype='multipart/x-mixed-replace; boundary=frame')


####################道路危害检测
def detect_frame_road(frame):
    # 用YOLO模型推理，返回带框的帧
    results = model_road(frame,device='cuda:0')
    result = results[0]
    result_frame = result.plot()  # 绘制检测框
    return result_frame

def generate_frames_road(video_path):
    while True:  # 添加无限循环
        cap = cv2.VideoCapture(video_path)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            result_frame = detect_frame_road(frame)
            _, buffer = cv2.imencode('.jpg', result_frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        cap.release()
        # 视频播放完毕后，重新开始
        print("视频播放完毕，重新开始")

@app.route('/detect_video_road')
def detect_video_road():
    # if 'video' not in request.files:
    #     return "No video uploaded", 400
    # video_file = request.files['video']
    # with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp:
    #     video_file.save(temp.name)
    video_path = "daoluquexian.mp4"
    return Response(generate_frames_road(video_path),
                        mimetype='multipart/x-mixed-replace; boundary=frame')

####################摔倒检测
def detect_frame_fall(frame):
    # 用YOLO模型推理，返回带框的帧
    results = model_fall(frame,device='cuda:0')
    result = results[0]
    result_frame = result.plot()  # 绘制检测框
    return result_frame

def generate_frames_fall(video_path):
    while True:  # 添加无限循环
        cap = cv2.VideoCapture(video_path)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            result_frame = detect_frame_fall(frame)
            _, buffer = cv2.imencode('.jpg', result_frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        cap.release()
        # 视频播放完毕后，重新开始
        print("视频播放完毕，重新开始")

@app.route('/detect_video_fall')
def detect_video_fall():
    # if 'video' not in request.files:
    #     return "No video uploaded", 400
    # video_file = request.files['video']
    # with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp:
    #     video_file.save(temp.name)
    video_path = "falldown.mp4"
    return Response(generate_frames_fall(video_path),
                        mimetype='multipart/x-mixed-replace; boundary=frame')


#################交通综合安全评估图数据
def AirQualityData():
    AirQuality = np.random.randint(50,100,size=6).tolist()
    return AirQuality


##############温度图数据
CongestionTrend_time_list = []
CongestionTrend_value_list = []

def CongestionTrendData():
    # 获取当前时间，并格式化为"小时:分钟"
    current_time = time.strftime('%H:%M', time.localtime())

    # 生成10到50之间的随机数
    random_value = random.randint(10, 50)

    # 添加新的时间和随机数到列表
    CongestionTrend_time_list.append(current_time)
    CongestionTrend_value_list.append(random_value)

    # 确保每个列表最多只有6个元素
    if len(CongestionTrend_time_list) > 6:
        CongestionTrend_time_list.pop(0)
    if len(CongestionTrend_value_list) > 6:
        CongestionTrend_value_list.pop(0)

    return {"CongestionTrend_time_list":CongestionTrend_time_list,"CongestionTrend_value_list": CongestionTrend_value_list}

#######################人员密度柱状图
# 初始化五个数组
PopulationHeatmap_times = []
PopulationHeatmap_data_A = []
PopulationHeatmap_data_B = []
PopulationHeatmap_data_C = []
PopulationHeatmap_data_D = []

def PopulationHeatmapData():
    # 获取当前时间，格式为 "HH:MM"
    current_time = datetime.now().strftime('%H:%M')

    # 添加到时间数组
    PopulationHeatmap_times.append(current_time)

    # 添加随机数到四个数据数组
    PopulationHeatmap_data_A.append(random.randint(0, 90))
    PopulationHeatmap_data_B.append(random.randint(0, 90))
    PopulationHeatmap_data_C.append(random.randint(0, 90))
    PopulationHeatmap_data_D.append(random.randint(0, 90))

    # 保持最多6个数据
    for arr in [PopulationHeatmap_times, PopulationHeatmap_data_A, PopulationHeatmap_data_B, PopulationHeatmap_data_C, PopulationHeatmap_data_D]:
        if len(arr) > 5:
            arr.pop(0)
    return {"PopulationHeatmap_times": PopulationHeatmap_times,
            "PopulationHeatmap_data_A": PopulationHeatmap_data_A,
            "PopulationHeatmap_data_B":PopulationHeatmap_data_B,
            "PopulationHeatmap_data_C":PopulationHeatmap_data_C,
            "PopulationHeatmap_data_D":PopulationHeatmap_data_D
            }


#####################个区域用电图数据
PowerHeatmap_times = []
PowerHeatmap_data_A = []
PowerHeatmap_data_B = []
PowerHeatmap_data_C = []
PowerHeatmap_data_D = []
def PowerHeatmapData():
    # 获取当前时间，格式为 "HH:MM"
    current_time = datetime.now().strftime('%H:%M')

    # 添加到时间数组
    PowerHeatmap_times.append(current_time)

    # 添加随机数到四个数据数组
    PowerHeatmap_data_A.append(random.randint(0, 800))
    PowerHeatmap_data_B.append(random.randint(0, 800))
    PowerHeatmap_data_C.append(random.randint(0, 800))
    PowerHeatmap_data_D.append(random.randint(0, 800))

    # 保持最多6个数据
    for arr in [PowerHeatmap_times, PowerHeatmap_data_A, PowerHeatmap_data_B, PowerHeatmap_data_C, PowerHeatmap_data_D]:
        if len(arr) > 5:
            arr.pop(0)
    return {"PowerHeatmap_times": PowerHeatmap_times,
            "PowerHeatmap_data_A": PowerHeatmap_data_A,
            "PowerHeatmap_data_B":PowerHeatmap_data_B,
            "PowerHeatmap_data_C":PowerHeatmap_data_C,
            "PowerHeatmap_data_D":PowerHeatmap_data_D
            }

##########################实时交通趋势图数据
# 初始化五个数组
TrafficHeatmap_times = []
TrafficHeatmap_data_A = []
TrafficHeatmap_data_B = []
TrafficHeatmap_data_C = []
TrafficHeatmap_data_D = []

def TrafficHeatmapData():
    # 获取当前时间，格式为 "HH:MM"
    current_time = datetime.now().strftime('%H:%M')

    # 添加到时间数组
    TrafficHeatmap_times.append(current_time)

    # 添加随机数到四个数据数组
    TrafficHeatmap_data_A.append(random.randint(0, 80))
    TrafficHeatmap_data_B.append(random.randint(0, 80))
    TrafficHeatmap_data_C.append(random.randint(0, 80))
    TrafficHeatmap_data_D.append(random.randint(0, 80))

    # 保持最多6个数据
    for arr in [TrafficHeatmap_times, TrafficHeatmap_data_A, TrafficHeatmap_data_B, TrafficHeatmap_data_C, TrafficHeatmap_data_D]:
        if len(arr) > 5:
            arr.pop(0)
    return {"TrafficHeatmap_times": TrafficHeatmap_times,
            "TrafficHeatmap_data_A": TrafficHeatmap_data_A,
            "TrafficHeatmap_data_B":TrafficHeatmap_data_B,
            "TrafficHeatmap_data_C":TrafficHeatmap_data_C,
            "TrafficHeatmap_data_D":TrafficHeatmap_data_D
            }

#######################公共交通图数据
def TransitStatusData():
    TransitStatus = np.random.randint(100,2000,size=3).tolist()
    return TransitStatus

@app.route('/getEchartsData')
def getEchartsData():
    AirQuality = AirQualityData()
    CongestionTrend = CongestionTrendData()
    PopulationHeatmap = PopulationHeatmapData()
    PowerHeatmap = PowerHeatmapData()
    TransitStatus = TransitStatusData()
    TrafficHeatmap = TrafficHeatmapData()
    data = {
        'AirQuality': AirQuality,
        'CongestionTrend':CongestionTrend,
        'PopulationHeatmap':PopulationHeatmap,
        'PowerHeatmap':PowerHeatmap,
        'TrafficHeatmap':TrafficHeatmap,
        'TransitStatus':TransitStatus
    }
    return {"data":data,"mes":"ok","code":"200"}

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
