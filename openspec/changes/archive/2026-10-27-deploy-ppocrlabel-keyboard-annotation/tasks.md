## 1. 标注环境与工具部署

- [x] 1.1 在当前虚拟环境（`.venv`）中安装 `pyqt5` 与 `PPOCRLabel` 标注工具依赖，并运行 Python 导入测试验证包安装完整无冲突。
- [x] 1.2 编写标注工具一键启动脚本 `scripts/run_label.bat`，配置自动定位 `exampledata/` 图像目录与加载 `configs/rec/keyboard_dict.txt`，验证双击或命令行启动能正常拉起 GUI 窗口。
- [x] 1.3 编制特殊符号快速查阅与录入映射手册 `configs/rec/symbol_quickref.txt`，列出所有非文字图标（`⌫`, `↵`, `⇧`, `␣`, `🎤`, `←`, `↑`, `→`, `↓` 等）的 Unicode 码点与复制粘贴样例，验证对照字典无遗漏。

## 2. 30 张样例图像标注执行（Tight Text-Region Mode）

- [x] 2.1 启动 PPOCRLabel 载入 `exampledata/` 目录，执行半自动预检测与识别，微调 DB 检出阈值以适应密集目标元素。
- [x] 2.2 依照“紧贴字符轮廓”（Tight Text-Region Mode）与“单字符 Unicode 映射”规范，完成前 15 张图像（1.png ~ 15.png）的边框校准与文字/图标标注。
- [x] 2.3 针对后 15 张图像（16.png ~ 30.png，含无边框候选字栏、英文大小写及特殊符号面板）完成高精度标注，确保次要角标与虚构键帽边框均已剔除。
- [x] 2.4 保存并导出 PPOCRLabel 标注文件（生成 `exampledata/Label.txt` 与 `exampledata/fileState.txt`），验证 30 张图像全部处于已完成状态。

## 3. 字典符合性自动化校验与数据集导出

- [x] 3.1 编写标注数据校验与转换脚本 `scripts/verify_and_convert_annotations.py`，实现多边形坐标几何有效性检查、未登录字符（OOV）实时拦截与详细定位报错。
- [x] 3.2 运行校验脚本对 `exampledata/Label.txt` 进行全量字符比对，确保所有标注文本 100% 存在于 `configs/rec/keyboard_dict.txt`，验证 OOV 错误数为 0 并输出字符频次报表。
- [x] 3.3 运行数据集转换模块，生成检测标注文件（`train_det.txt`）以及目标元素裁剪切片（`crop_img/`）与识别标注文件（`train_rec.txt`），抽样验证裁剪小图与识别标签完全对应。
