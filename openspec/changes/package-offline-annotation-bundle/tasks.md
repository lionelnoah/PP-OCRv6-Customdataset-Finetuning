## 1. OpenVINO 离线 OCR 适配器与定制版 PPOCRLabel 封装

- [x] 1.1 实现 `OpenVINOKeyboardOCR`、`OpenVINOKeyboardRecognizer` 与 `OpenVINOKeyboardDetector` 离线推理模块（加载 `det_openvino.xml`、`rec_openvino.xml` 与 `keyboard_dict.txt`），并通过单图与切片推理测试验证返回的字典格式与 `PPOCRLabel` 接口完全兼容
- [x] 1.2 将 `PPOCRLabel 3.1.6` 源码抽取并改造为脱离 `paddle`/`paddleocr` 在线依赖的独立版本，接入 `OpenVINOKeyboardOCR` 适配器以支持 GUI 内“自动标注 (`Ctrl+Shift+R`)”、“重新识别”与“单框重新识别”，验证无 `paddle` 环境下导入不报错

## 2. 离线标注便携包自动化构建脚本与入口工具

- [x] 2.1 编写一键打包构建脚本 `scripts/build_annotation_bundle.py`，自动抽取独立 Python 3.10 核心运行时及 GUI/OpenVINO 必需 `site-packages` 至 `release/keyboard_annotation_offline_bundle/python_env/`，并验证该独立 `python.exe` 可脱离系统 Python 正常导入 `PyQt5`、`openvino`、`cv2`、`shapely`
- [x] 2.2 在便携包中配置 `app/scripts/launch_label.py`、`batch_preannotate.py`、`verify_and_convert_annotations.py` 以及根目录快捷批处理（`1_启动标注工具.bat`、`2_一键预标注图片.bat`、`3_校验并导出数据集.bat`）与使用说明文档，同时拷入默认 30 张 `exampledata/` 样例数据与标注文件

## 3. 端到端离线验证与 ZIP 发行包生成

- [x] 3.1 使用便携包内置 `python_env/python.exe` 执行离线烟雾测试（验证 `PPOCRLabel` 主窗口初始化、`OpenVINOKeyboardOCR` 自动预标注与单框重识别、`3_校验并导出数据集.bat` 100% 字典闭包校验全部通过）
- [x] 3.2 生成最终压缩发行包 `release/keyboard_annotation_offline_bundle.zip` 并校验文件完整性与压缩包体积
