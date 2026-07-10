# 模板图片目录

请把 9 张需要识别的标准图像裁剪成单独图片，放在本目录下。

文件名需要和 `config/template_rescue_levels.json` 中的 `file` 字段一致：

```text
level1_trapped_person.png
level1_injured_person.png
level1_fire_person.png
level2_hazard_container.png
level2_flood_forest.png
level2_landslide.png
level3_damaged_building.png
level3_fire.png
level3_water.png
```

裁剪建议：

- 只保留标识或目标图像本体，尽量不要带标题、页码、表格线和大面积背景。
- 模板来源要尽量接近实际识别对象：屏幕显示就从同一套屏幕图片裁剪，打印纸识别就用打印纸拍摄或扫描后的图。
- 图片尽量清晰、正对、无遮挡。
- 如果同一类别会出现明显大小、距离或轻微角度变化，可以在确认基础流程后扩展配置，为同一等级增加多张模板。
