def draw_rect_and_tabel(self, results, img):
    now_img = img.copy()
    location_list = results.boxes.xyxy.tolist()
    self.location_list = [list(map(int, e)) for e in location_list]
    cls_list = results.boxes.cls.tolist()
    self.cls_list = [int(i) for i in cls_list]
    self.conf_list = results.boxes.conf.tolist()
    self.conf_list = ['%.2f %%' % (each * 100) for each in self.conf_list]

    for loacation, type_id, conf in zip(self.location_list, self.cls_list, self.conf_list):
        type_id = int(type_id)
        color = self.colors(int(type_id), True)
        now_img = tools.drawRectBox(now_img, loacation, Config.CH_names[type_id], self.fontC, color)

    self.img_width, self.img_height = self.get_resize_size(now_img)
    resize_cvimg = cv2.resize(now_img, (self.img_width, self.img_height))
    pix_img = tools.cvimg_to_qpiximg(resize_cvimg)
    self.ui.label_15.setPixmap(pix_img)
    self.ui.label_15.setAlignment(Qt.AlignCenter)


def nms(boxes, scores, iou_threshold):
    """
    非最大值抑制函数
    :param boxes: 检测框列表，形状为 (N, 4)，其中 N 是检测框的数量，4 表示 (x1, y1, x2, y2)
    :param scores: 检测框的得分列表，形状为 (N,)
    :param iou_threshold: IoU 阈值，用于判断两个检测框是否重叠
    :return: 保留的检测框的索引列表
    """
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= iou_threshold)[0]
        order = order[inds + 1]
    return keep