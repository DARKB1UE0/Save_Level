#!/usr/bin/env python3
from pathlib import Path
import json
import sys

import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rescue_vision.template_matcher import (
    TemplateMatcher,
    draw_template_detections,
    infer_level_from_template_detections,
    load_template_config,
)


class TemplateRescueVisionNode:
    def __init__(self) -> None:
        template_dir = rospy.get_param("~template_dir", str(ROOT / "templates"))
        config_path = rospy.get_param("~config", str(ROOT / "config" / "template_rescue_levels.json"))
        threshold = float(rospy.get_param("~threshold", 0.72))
        use_edges = bool(rospy.get_param("~edges", False))
        image_topic = rospy.get_param("~image_topic", "/camera/image_raw")

        self.bridge = CvBridge()
        self.config = load_template_config(config_path)
        self.matcher = TemplateMatcher(template_dir, self.config, threshold=threshold, use_edges=use_edges)
        self.result_pub = rospy.Publisher("~result", String, queue_size=10)
        self.image_pub = rospy.Publisher("~annotated", Image, queue_size=1)
        self.subscriber = rospy.Subscriber(image_topic, Image, self.on_image, queue_size=1, buff_size=2**24)

    def on_image(self, message: Image) -> None:
        frame = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        detections = self.matcher.match(frame)
        rescue_level = infer_level_from_template_detections(detections, self.config)
        payload = {
            "stamp": message.header.stamp.to_sec(),
            "rescue_level": rescue_level,
        }
        self.result_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

        annotated = draw_template_detections(frame, detections, rescue_level["label"])
        out_msg = self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
        out_msg.header = message.header
        self.image_pub.publish(out_msg)


def main() -> None:
    rospy.init_node("template_rescue_vision_node")
    TemplateRescueVisionNode()
    rospy.spin()


if __name__ == "__main__":
    main()
