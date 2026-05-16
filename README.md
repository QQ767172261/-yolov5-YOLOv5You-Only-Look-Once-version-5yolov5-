基于深度学习的多行人检测算法，使用YOLOv5（You Only Look Once version 5）yolov5多目标行人检测识别系统
@[toc]
以下文字及代码仅供参考学习。

基于深度学习的多行人检测算法（yolov5）
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e40f222524a244ffae87f2e09d9c5222.png)

行人检测是指从图像或视频等视觉数据中检测出行人目标，并且标记出行人的位置和在图像中的大小，最后标注出行人所在的位置，是典型的目标检测问题。本题目需要研究基于深度学习的多行人检测算法使用到的基础知识以及算法。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d7f3ee9628544e5887bfff3eeb6ac558.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/62f7f2fb9986434eb30d5ab7e68719cd.png)
基于深度学习的多行人检测算法，使用YOLOv5（You Only Look Once version 5），
是一个非常有效的解决方案。YOLOv5是一种实时目标检测模型，它在速度和精度之间取得了很好的平衡，非常适合处理行人检测任务。

### 基础知识

#### 1. 深度学习与卷积神经网络（CNN）
- **深度学习**：一种机器学习方法，通过构建多层神经网络来模拟人脑的工作机制，从而实现对复杂数据的学习和理解。
- **卷积神经网络（CNN）**：专门用于处理具有网格结构拓扑的数据，如图像。CNN通过卷积层、池化层和全连接层等结构提取图像特征。

#### 2. 目标检测
- **目标检测**：不仅需要识别图像中是否存在特定的目标，还需要确定这些目标的位置和大小。通常用边界框（bounding box）来表示目标的位置和大小。
- **YOLO系列**：YOLO是一种端到端的目标检测框架，它将目标检测问题转化为回归问题，直接从图像中预测边界框和类别概率。

#### 3. YOLOv5
- **特点**：YOLOv5是YOLO系列的一个版本，具有更快的训练速度和更高的精度。它引入了多种优化技术，如Mosaic数据增强、自适应锚点生成等。
- **架构**：YOLOv5采用了一种名为CSPNet的主干网络，以及PANet作为特征金字塔网络，以提高特征提取和融合的能力。

### 算法流程

#### 1. 数据准备
- **数据集**：选择或创建一个包含行人标注的图像数据集，常用的有COCO、CityPersons等。
- **标注工具**：使用LabelImg等工具进行标注，生成对应的标签文件。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/845f593ee1fc42218ee2df9c051a1031.png)

#### 2. 环境搭建
确保安装了必要的库和依赖项：
```bash
pip install torch torchvision torchaudio
git clone https://github.com/ultralytics/yolov5.git
cd yolov5
pip install -r requirements.txt
```

#### 3. 训练模型
使用YOLOv5进行训练：
```bash
python train.py --img 640 --batch 16 --epochs 100 --data coco.yaml --weights yolov5s.pt
```

#### 4. 推理与部署
完成训练后，可以使用训练好的权重对新数据进行推理：
```bash
python detect.py --source path/to/new_images --weights runs/train/exp/weights/best.pt
```

### 详细代码

以下是一个基于YOLOv5的行人检测系统的Python代码示例，包括GUI界面和视频实时检测功能：

#### 1. 创建UI文件（`main_window.ui`）

你可以使用Qt Designer来创建UI文件，或者手动编写XML格式的UI文件。以下是一个简单的UI文件示例：

```xml
<ui version="4.0">
 <class>MainWindow</class>
 <widget class="QMainWindow" name="MainWindow">
  <property name="geometry">
   <rect>
    <x>0</x>
    <y>0</y>
    <width>800</width>
    <height>600</height>
   </rect>
  </property>
  <property name="windowTitle">
   <string>基于深度学习的多行人检测算法研究</string>
  </property>
  <widget class="QWidget" name="centralWidget">
   <layout class="QVBoxLayout" name="verticalLayout">
    <item>
     <widget class="QLabel" name="videoLabel">
      <property name="text">
       <string>视频实时检测</string>
      </property>
      <property name="alignment">
       <set>Qt::AlignCenter</set>
      </property>
     </widget>
    </item>
    <item>
     <widget class="QPushButton" name="uploadVideoButton">
      <property name="text">
       <string>上传视频文件</string>
      </property>
     </widget>
    </item>
    <item>
     <widget class="QPushButton" name="stopDetectionButton">
      <property name="text">
       <string>停止检测</string>
      </property>
     </widget>
    </item>
   </layout>
  </widget>
 </widget>
 <resources/>
 <connections/>
</ui>
```

#### 2. 将UI文件转换为Python代码

使用`pyuic5`工具将`.ui`文件转换为Python代码：

```bash
pyuic5 main_window.ui -o main_window_ui.py
```

#### 3. 主程序文件（`main.py`）

```python
import sys
import cv2
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog
from PyQt5.QtGui import QImage, QPixmap
from main_window_ui import Ui_MainWindow
from yolov5.models.experimental import attempt_load
from yolov5.utils.datasets import LoadStreams, LoadImages
from yolov5.utils.general import non_max_suppression, scale_coords
from yolov5.utils.torch_utils import select_device

class PedestrianDetection(QMainWindow, Ui_MainWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.device = select_device('cpu')  # 使用CPU进行推理
        self.model = attempt_load('runs/train/exp/weights/best.pt', map_location=self.device)

        self.uploadVideoButton.clicked.connect(self.upload_video)
        self.stopDetectionButton.clicked.connect(self.stop_detection)

        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.detect_pedestrians)

    def upload_video(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Videos (*.mp4 *.avi);;All Files (*)", options=options)
        if file_name:
            self.cap = cv2.VideoCapture(file_name)
            self.timer.start(30)  # 每30毫秒更新一次帧

    def stop_detection(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            self.timer.stop()

    def detect_pedestrians(self):
        ret, frame = self.cap.read()
        if not ret:
            self.stop_detection()
            return

        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (640, 640))
        img = img.transpose((2, 0, 1))[::-1]  # HWC to CHW, BGR to RGB
        img = np.ascontiguousarray(img)

        img = torch.from_numpy(img).to(self.device)
        img = img.float() / 255.0  # 0 - 255 to 0.0 - 1.0
        if len(img.shape) == 3:
            img = img[None]

        pred = self.model(img)[0]
        pred = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45)

        for det in pred:
            if len(det):
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], frame.shape).round()

                for *xyxy, conf, cls in reversed(det):
                    label = f'person {conf:.2f}'
                    plot_one_box(xyxy, frame, label=label, color=(0, 255, 0), line_thickness=2)

        height, width, channel = frame.shape
        bytes_per_line = 3 * width
        q_img = QImage(frame.data, width, height, bytes_per_line, QImage.Format_RGB888)
        self.videoLabel.setPixmap(QPixmap.fromImage(q_img))

if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = PedestrianDetection()
    ex.show()
    sys.exit(app.exec_())
```


