#!/usr/bin/env python3
from pathlib import Path
import json
import sys

import cv2
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rescue_vision import YoloOnnxDetector, infer_rescue_level, load_class_names, load_rescue_config
from rescue_vision.detector import draw_detections


class RescueVisionNode:
    def __init__(self) -> None:
        model = rospy.get_param("~model", str(ROOT / "models" / "best.onnx"))
        classes = rospy.get_param("~classes", str(ROOT / "config" / "rescue_levels.json"))
        rescue_config = rospy.get_param("~rescue_config", str(ROOT / "config" / "rescue_levels.json"))
        img_size = int(rospy.get_param("~img_size", 640))
        conf = float(rospy.get_param("~conf", 0.35))
        iou = float(rospy.get_param("~iou", 0.45))
        image_topic = rospy.get_param("~image_topic", "/camera/image_raw")

        self.bridge = CvBridge()
        self.config = load_rescue_config(rescue_config)
        self.detector = YoloOnnxDetector(model, load_class_names(classes), img_size, conf, iou)
        self.result_pub = rospy.Publisher("~result", String, queue_size=10)
        self.image_pub = rospy.Publisher("~annotated", Image, queue_size=1)
        self.subscriber = rospy.Subscriber(image_topic, Image, self.on_image, queue_size=1, buff_size=2**24)

    def on_image(self, message: Image) -> None:
        frame = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        detections = self.detector.detect(frame)
        rescue_level = infer_rescue_level(detections, self.config)
        payload = {
            "stamp": message.header.stamp.to_sec(),
            "rescue_level": rescue_level,
            "detections": [item.to_dict() for item in detections],
        }
        self.result_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

        annotated = draw_detections(frame, detections, rescue_level["label"])
        out_msg = self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
        out_msg.header = message.header
        self.image_pub.publish(out_msg)


def main() -> None:
    rospy.init_node("rescue_vision_node")
    RescueVisionNode()
    rospy.spin()


if __name__ == "__main__":
    main()
