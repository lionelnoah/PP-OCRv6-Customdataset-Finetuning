## Why

本地新增完成了 `data/OCR1`（196 张）与 `data/OCR2`（195 张）真实采集目标图像标注，连同原有 `exampledata`（30 张）合计达到 **421 张真实标注图像（16,696 个标注框）**。全量扫描发现新标注中包含 **16 个超出当前 211 字词表的真实功能键汉字**（以及少量 PPOCRLabel 默认未编辑占位符 `"待识别"` / 空标签需清洗），同时现有词表中同时存在半角 `%`（`U+0025`）与全角 `％`（`U+FF05`）导致同形异码类别竞争；需要将词表规范化扩充并保障训练/测试双向兼容，将 421 张真实数据增强扩充至 **3,000 张全量目标区域数据集**，并同步至更换 IP 后的远程 8GB+ GPU 训练机（`<REMOTE_IP>`）完成 V2 模型训练、导出与评测闭环。

## What Changes

- **新标注全量审计、占位符清洗与词表规范化扩充（`211 -> 226` 字符）**：
  - 遍历 `exampledata`（30 张）、`data/OCR1`（196 张，含 `.bmp`/`.jpg`/`.png` 及 RGBA 图）与 `data/OCR2`（195 张）共 421 张标注数据，将新出现的 **16 个真实目标区域功能键汉字**（`一`、`下`、`半`、`址`、`学`、`常`、`格`、`标`、`用`、`网`、`络`、`认`、`角`、`项`、`继`、`续`，源自 `"网络"`、`"网址"`、`"常用"`、`"半"`、`"角标"`、`"数学"`、`"下一项"`、`"确认"`、`"继续"`、`"空格"`）纳入 `configs/rec/keyboard_dict.txt` 与 `scripts/build_dict.py`；
  - 清洗 `data/OCR2/Label.txt` 中残留的 PPOCRLabel 未编辑占位符（`254.png#14` 空标签表情图标→`"###"`、`323.png#41..67` 共 27 个键帽上角标 `"待识别"`→`"###"`、`305.png#35` `"待识别"`→`"英"`、`402.png#25` `"待识别"`→`"#"`），避免将非目标元素字符 `待/识/别` 误纳入词表；
  - **百分号去重统一**：移除词表第 141 行在全部 421 张真机标注中出现次数为 `0` 的全角百分号 `％`（`U+FF05`），仅保留第 5 行真实出现 `109` 次的 ASCII 半角百分号 `%`（`U+0025`），消除视觉同形异码导致的 CTC 概率分流与评测误判（最终词表由 `211` 字符更新为 **`226` 字符**，CTC 输出类别数 `C = 228`）。
- **词表变更下的训练热启动与测试/推理双向兼容机制**：
  - **训练端兼容（Warm-Start Head Remapping）**：提供基于字符映射的预训练权重热启动迁移机制，从现有 V2 最优权重（`output/rec_finetune_v2/best_accuracy`）100% 继承 Backbone 与 Neck 参数，并按字符语义精确重映射 `CTCHead`（`fc`）与 `NRTRHead`（`word_emb`、`tgt_word_prj`）中全部 210 个存量共享字符及 `Blank`/空格通道权重，仅对新增 16 个汉字通道做初始化，避免因 `out_channels` 变化导致分类头整层丢弃重训；
  - **导出与测试/推理端兼容**：在 `tools/export_model.py` 导出 OpenVINO IR 时将匹配的 `keyboard_dict.txt` 与更新后的 `special_symbol_mapping.json` 随模型同目录固化至 `output/inference_v2/rec/`；在 `tools/infer_openvino.py`、`scripts/evaluate_and_visualize.py`、`scripts/visualize_predictions_only.py` 中增加模型输出维度（`C = len(dict) + 2`）自动对齐与同目录词表回退校验，防止新旧模型与词表混用引发索引错位，并在校验/评测环节统一将 `％`（`U+FF05`）归一化为 `%`（`U+0025`）。
- **基于 421 张多源真机模板扩充构建 3,000 张均衡增强数据集**：
  - 升级多源数据集校验与合成流水线（`scripts/synthesize_keyboard_dataset.py`），统一摄取 `exampledata`（30 张）+ `data/OCR1`（196 张）+ `data/OCR2`（195 张）共 **421 张真实标注图**（自动处理 `.bmp`/`.jpg`/`.png` 及 RGBA→BGR 转换），结合零旋转多尺度缩放、色温/色调抖动、传感器高斯噪声、模糊/JPEG 压缩模拟、同行基线对齐裁剪与 `DeficitSampler` 词表动态均衡采样（覆盖新增多字符功能键组合），生成 **2,579 张合成增强目标图**，构成总计 **3,000 张全量检测与识别数据集**，并划分分层训练/验证集（同时保留 30 张基准集回归评测）。
- **远程训练工作站 IP 迁移（`<REMOTE_IP>`）与 V2 全量同步训练闭环**：
  - 更新 `scripts/remote_4060.ps1`、`scripts/run_sequential_training.py` 等远程管理脚本，支持通过参数/环境变量配置远程目标主机与 IP；
  - 优化 SMB `robocopy /MT:16` / WinRM 增量同步规则（排除冗余 `.rar`/`.zip` 压缩包并清理远端过期合成切片目录），将完整数据集与 226 字词表同步至 `<REMOTE_IP>`（`<REMOTE_PROJECT_DIR>`），按后台顺序训练方案依次执行 V2 识别与检测模型训练、拉取最优权重、导出 OpenVINO IR（`output/inference_v2/`）并完成端到端评测验证。

## Capabilities

### New Capabilities
<!-- None -->

### Modified Capabilities
- `keyboard-recognition-training`: 扩充自定义精简字典规范（新增 16 个功能键汉字、移除冗余全角 `％` 至 226 字）、新增词表扩充下的预训练分类头权重按字符重映射与推理端模型-词表维度兼容校验要求，并将多源实测数据校验与长尾均衡合成扩充规模升级至 421 张实测 + 2,579 张增强共 3,000 张全量图像。
- `remote-winrm-management`: 将远程 8GB+ GPU 训练工作站默认连接支持通过参数与环境变量灵活配置，完善大规模（3,000 张）数据集增量同步过滤与远端陈旧切片清理规则，并支持显式指定 `v2` 配置档执行远程后台检测与识别顺序训练。

## Impact

- **词表与配置文件**：`configs/rec/keyboard_dict.txt`、`configs/rec/symbol_quickref.txt`、`configs/rec/PP-OCRv6_keyboard_finetune_v2.yml`、`configs/det/PP-OCRv6_det_keyboard_finetune_v2.yml`
- **数据清洗、合成与构建脚本**：`data/OCR2/Label.txt`（仅修复 4 张图的未编辑占位符）、`scripts/build_dict.py`、`scripts/verify_and_convert_annotations.py`、`scripts/synthesize_keyboard_dataset.py`
- **训练、导出与推理/评测兼容模块**：`tools/train_rec.py`、`tools/export_model.py`、`tools/infer_openvino.py`、`scripts/evaluate_and_visualize.py`、`scripts/visualize_predictions_only.py`
- **远程同步与训练编排脚本**：`scripts/remote_4060.ps1`、`scripts/run_sequential_training.py`（及 `scripts/run_tiny_pipeline.py` 中的旧 IP 引用）
- **模型与下游产物**：远程训练回传并导出的新版 V2 模型（`output/rec_finetune_v2/`、`output/det_finetune_v2/`、`output/inference_v2/` 及其同目录绑定的 226 字词表与映射配置）。
