from ultralytics import YOLO
import os

# 确保目录存在
os.makedirs("output/val", exist_ok=True)  # 新建干净的输出目录

model_path = "/root/autodl-tmp/yolov8/runs/detect/train10/weights/best.pt"  # 改为上一步找到的实际路径
model = YOLO(model_path)

# 数据集路径也需要检查是否是绝对路径
data_yaml = "/root/autodl-tmp/yolov8/datasets/helmetData/data.yaml"  # 确认路径正确
# 指定自定义保存路径
test_results = model.val(
    data=data_yaml,
    split="test",
    save_json=True,    # 保存JSON格式结果
    save_txt=False,    # 避免txt输出冲突
    project="output",  # 自定义输出目录
    name="val"         # 子目录名称
)

print(f"测试集mAP50: {test_results.box.map50:.3f}")