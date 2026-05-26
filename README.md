# 基于YOLOv8的驾驶员头盔检测系统
一个基于**YOLOv8**深度学习算法与**PyQt5**可视化界面的驾驶员头盔实时检测系统，可对图片、视频、摄像头流进行头盔佩戴、未佩戴、非机动车三类目标检测，支持结果可视化、数据保存与进度显示。

## 项目简介
本项目针对非机动车驾驶员头盔佩戴检测场景，采用YOLOv8n轻量化模型训练，集成PyQt5构建图形化操作界面，实现**多源输入检测、实时框选标注、结果表格展示、检测结果保存**等完整功能。
- 检测类别：头盔(helmet)、未佩戴(without)、非机动车(two_wheeler)
- 输入方式：单张图片、批量图片、本地视频、实时摄像头
- 核心特性：实时推理、中文标注、非极大值抑制(NMS)、进度条显示、结果导出
![结果实例](example/test1_detect_result.jpg)
---

## 环境依赖
```
Python >= 3.8
PyTorch >= 2.0.0
torchvision >= 0.15.0
ultralytics >= 8.3.107
PyQt5 >= 5.15.9
opencv-python >= 4.8.0
numpy >= 1.23.0
Pillow >= 9.0.0
```

一键安装依赖：
```bash
pip install -r requirements.txt
```

---

## 项目结构
```
.
├── project/                     # 项目相关文件目录
├── ultralytics-main/            # Ultralytics YOLO源码库
├── ui_designer/                 # Qt界面设计相关文件
│   ├── __pycache__/             # Python缓存文件
│   ├── image/                   # 界面使用的图片资源
│   ├── TestFiles/               # 界面相关测试文件
│   ├── __init__.py
│   ├── main.py                  # Qt Designer生成的UI转换文件
│   ├── main.ui                 # Qt Designer原始UI文件
│   ├── precess_bar.py          # 视频保存进度条组件
│   ├── QssLoader.py            # QSS样式加载器
│   ├── style.css               # 界面样式文件
│   ├── ziyuanbao.qrc           # Qt资源文件
│   └── ziyuanbao_rc.py         # Qt资源文件编译后的Python代码
├── CameraTest.py               # 摄像头实时检测测试脚本
├── Config.py                   # 项目配置文件（类别、路径、模型地址）
├── detect_tools.py             # 检测工具库（绘图、格式转换、中文标注）
├── imgTest.py                  # 单张图片推理测试脚本
├── MainProgram.py              # 主程序入口（PyQt5界面 + 检测逻辑）
├── requirements.txt            # 依赖清单
├── show.py                     # 绘制框表、NMS实现工具
├── test.py                     # 模型测试与评估脚本
├── train.py                    # YOLOv8模型训练脚本
├── VideoTest.py                # 视频推理测试脚本
├── yolov8n.pt                  # 预训练模型权重文件
└── ziyuanbao_rc.py             # 界面资源文件（图标等）
```

---

## 快速使用

### 1. 模型训练
1. 准备头盔检测数据集，配置`data.yaml`
2. 运行训练脚本：
```bash
python train.py
```
训练参数：
- 轮数：150 epochs
- 批次：32
- 输入尺寸：640×640
- 训练完成后权重保存于`runs/train/weights/best.pt`

### 2. 模型测试
评估模型在测试集上的精度：
```bash
python test.py
```
### 3. 启动主程序
直接运行可视化界面：
```bash
python MainProgram.py
```
*运行成功后会显示以下界面：*
![界面展示](example/系统截图.png)
---


## 功能说明
### 1. 图片检测
- 点击图片图标，选择单张/批量图片
- 自动检测并显示框选结果
- 表格展示：序号、路径、类别、置信度、坐标
- 支持一键保存检测结果图

### 2. 视频检测
- 选择本地视频进行逐帧检测
- 实时显示检测画面与信息
- 支持保存检测后视频（带进度条）
- 按`Q`退出播放

### 3. 摄像头检测
- 自动识别可用摄像头
- 实时画面检测与标注
- 显示目标类别、置信度、位置、检测耗时

### 4. 结果展示
- 中文标签：头盔/未佩戴/非机动车
- 表格信息：完整检测数据
- 耗时统计、目标数量统计
![图片检测示例](example/test1_detect_result.jpg)
---

## 界面操作
![以图片为示例的界面展示](example/系统推理.png)
1. **文件导入区**
   - 🖼️：打开图片
   - 🎞️：打开视频
   - 📹：打开/关闭摄像头

2. **检测结果区**
   - 用时：单帧推理时间
   - 目标数目：当前检测到的目标数
   - 类型/置信度：首个目标信息
   - 坐标：xmin, ymin, xmax, ymax

3. **操作区**
   - 保存：将检测结果保存到`save_data`
   - 退出：关闭程序

---

## 核心功能实现
### 1. 非极大值抑制(NMS)
`show.py`中实现纯numpy版NMS，过滤重复框：
```python
def nms(boxes, scores, iou_threshold):
    # 计算IoU并保留最优框
```

### 2. 中文标注绘制
`detect_tools.py`支持图片中文显示，解决OpenCV中文乱码问题。

### 3. 多线程保存视频
视频保存使用QThread子线程运行，避免界面卡顿，带进度条与取消功能。

### 4. 自动适配尺寸
图片/视频自动按比例缩放，适配界面显示区域。

---

## 配置说明（Config.py）
```python
model_path = 'runs/train/weights/best.pt'    # 模型路径
save_path = 'save_data'                      # 结果保存路径
names = {0: 'helmet', 1: 'without', 2: 'two_wheeler'}
CH_names = ['头盔', '未佩戴', '非机动车']
```

---

## 常见问题
1. **找不到模型文件**
   请将训练好的`best.pt`放入`runs/train/weights/`文件夹，或修改`Config.py`路径。

2. **摄像头无法打开**
   运行`CameraTest.py`自动查找可用摄像头ID。

3. **界面中文乱码**
   确保已加载字体文件，或替换`detect_tools.py`中的字体路径。

4. **视频保存失败**
   检查`save_data`目录是否存在，磁盘空间是否充足。

---

## 性能指标
- 模型：YOLOv8n
- 测试集mAP50：0.811
- 精确率：0.936
- 召回率：0.93
- 推理速度：CPU实时可用，GPU流畅运行

---

## 扩展方向
- 加入违规行为自动告警
- 支持RTSP网络摄像头流
- 增加数据集自动标注功能
- 模型轻量化/量化部署
- 对接交通管理后台系统
