## Why

当前基于 PP-OCRv6 与 DBNet 的密集字符界面端到端识别系统在 30 张实测目标区域基准（906 个目标目标元素）上的全量命中率（E2E Accuracy）仅为 76.93%（默认贪心解码下仅 69.54%），距离工业落地生产落地所要求的 90% 以上稳定识别率存在显著差距。

经过深入诊断分析，识别模型在真实目标元素切片（GT Crops）上的固有字符表征能力已经达到 92.83%（采用 Non-Blank Peak 恢复解码）。端到端精度受抑的本质原因包括：
1. **标点与细线符号的 CTC Blank 塌陷**：标点在键帽中像素占比不足 5%，贪心解码被高概率空白占领崩塌为空字符串 `""`（占标点错误的 80% 以上）。
2. **多字符目标元素的时序宽度瓶颈**：输入宽度固定为 80 像素，经 SVTR 骨干网络 8 倍降采样后仅剩 $T=10$ 个时间步，信息论容量不足导致 "ABC"、"PQRS" 等九宫格目标元素第 3/4 字符严重截断。
3. **合成数据与真实相机检测框抖动失配**：合成数据缺乏 $\pm 3\text{px}$ 空间扰动与多字重（Regular/Bold/Heavy）对比度强化，细笔画在缩放后特征信号衰减；同时 DBNet 检测后处理框扩张（`unclip_ratio=1.35`）导致微小标点 IoU 跌破 0.50 门槛产生假性漏检。

因此，必须在推理解码端、数据合成端、模型输入架构端以及检测后处理端进行全链路升级，彻底突破端到端 90% 以上精度门槛。

## What Changes

- **推理与评测端解码升级**：在所有评测与离线推理流水线（`scripts/evaluate_and_visualize.py`、`scripts/visualize_predictions_only.py` 等）中标准化集成 **CTC Non-Blank Peak Recovery（非空白峰值恢复解码）** 机制，彻底消除单字符标点被 CTC Blank 吞噬的问题。
- **识别模型输入分辨率升级 (W=160)**：将 PP-OCRv6 目标区域识别配置中的输入分辨率从 `[3, 48, 80]` 提升至 `[3, 48, 160]`，使 SVTR 时序时间步扩展至 $T=20$，为九宫格组合键提供充裕编码空间，杜绝 "ABC"、"PQRS" 多字符截断。
- **数据合成流水线升级（标点与组合键专项增强）**：
  - 在 `scripts/synthesize_keyboard_dataset.py` 中引入**多字重字体混合渲染（Regular / Bold / Heavy）**，提高细笔画符号边缘对比度；
  - 引入 $\pm 3\text{px}$ 的随机中心抖动（Bounding Box Jittering）与背景贴合噪声，增强模型对检测框位移与边缘裁切的鲁棒性；
  - 增加组合目标元素（ABC、PQRS、MNO、TUV、GHI、123、……、——）在合成数据中的样本配比与时序对齐。
- **DBNet 检测后处理与评估匹配调优**：
  - 针对 Tight Glyph 紧凑字符标注策略调整 `unclip_ratio`（从 1.35 优化至 1.10~1.15），显著提升细小标点与功能键的 IoU 匹配率（检测匹配率从 87.86% 跃升至 90%+）；
  - 在评测工具中提供面积自适应或双尺度 IoU 评测报告，精准定位几何偏差与文字偏差。
- **全链路重新训练、OpenVINO 导出与综合验证**：自动化执行数据重新合成、PP-OCRv6 识别微调、模型导出至 OpenVINO IR，并在全部 30 张实测目标区域上验证端到端准确率达成 $\ge 90\%$ 指标。

## Capabilities

### New Capabilities
<!-- 无新增能力领域，全部在现有密集字符界面训练与推理流水线内增强 -->

### Modified Capabilities
- `keyboard-recognition-training`: 增强端到端识别精度要求（E2E $\ge 90\%$）、标准化 CTC Non-Blank Peak 恢复解码策略、升级识别模型输入分辨率至 $W=160$ ($T=20$)、升级目标区域合成流水线的多字重与中心抖动生成规范、以及优化 DBNet 紧凑字符检测后处理匹配策略。

## Impact

- **模型配置**：修改 `configs/rec/PP-OCRv6_keyboard_finetune_8g.yml` 中的 `RecResizeImg` 尺寸为 `[3, 48, 160]`。
- **数据生成**：更新 `scripts/synthesize_keyboard_dataset.py`，加入多字重选择、标点 Jitter 渲染与多字符九宫格目标元素生成逻辑。
- **评测与诊断脚本**：统一 `scripts/diagnose_recognition_errors.py`、`scripts/evaluate_and_visualize.py` 与 `scripts/visualize_predictions_only.py` 中的解码策略与后处理阈值。
- **导出的 OpenVINO 模型**：重新导出固定输入动态或 $[1, 3, 48, 160]$ 的 `rec_openvino.xml` / `.bin`，保证生产环境端到端推理时延仍保持在 300ms 以内。
