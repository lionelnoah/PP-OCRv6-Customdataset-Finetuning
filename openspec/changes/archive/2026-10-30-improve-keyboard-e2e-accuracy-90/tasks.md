## 1. 推理解码与后处理统一 (Inference & Post-Processing Standardization)

- [x] 1.1 在评测与预测脚本（`scripts/evaluate_and_visualize.py`、`scripts/diagnose_recognition_errors.py`、`scripts/visualize_predictions_only.py`）中统一集成 CTC Non-Blank Peak Recovery 解码函数，运行 `diagnose_recognition_errors.py` 验证孤立切片基准识别率达到 92.83%（841/906）
- [x] 1.2 将 DBNet 后处理参数调优为 `unclip_ratio=1.10`、`thresh=0.30`、`box_thresh=0.45`，运行测试验证在 30 张图上检测匹配数提升至 816/906（匹配率 $\ge 90.0\%$）

## 2. 数据合成流水线专项增强 (Data Synthesis Pipeline Enhancement)

- [x] 2.1 在 `scripts/synthesize_keyboard_dataset.py` 中引入多字重字体（Regular, Bold, Heavy）混合渲染逻辑，并在标点符号上生效，验证生成的合成样本切片笔画清晰不模糊
- [x] 2.2 在 `scripts/synthesize_keyboard_dataset.py` 中增加 $\pm 3\text{px}$ 的随机中心抖动（Bounding Box Jittering）与背景贴合噪声，增强对检测裁切偏移的鲁棒性
- [x] 2.3 扩充九宫格与多字符组合目标元素（"ABC"、"PQRS"、"MNO"、"TUV"、"GHI"、"WXYZ"、"123"、"……"、"——"）的合成权重与样本配比，确保宽字符样本充足
- [x] 2.4 执行合成流水线重新生成增强目标区域数据集（370 张全图及相应裁剪切片），验证词表 100% 覆盖且 OOV 为 0

## 3. 识别模型配置与迁移微调 (PP-OCRv6 Training & Fine-Tuning)

- [x] 3.1 修改 `configs/rec/PP-OCRv6_keyboard_finetune_8g.yml`，将训练与评估阶段的输入分辨率升级为 `image_shape: [3, 48, 160]`
- [x] 3.2 启动 PP-OCRv6 识别微调任务（执行 `run_train_rec.bat 8g`，80 轮），记录训练日志，确认训练集与验证集准确率稳步收敛

## 4. OpenVINO 导出与端到端指标验证 (Export & End-to-End Validation)

- [x] 4.1 使用 Paddle2ONNX 与 OpenVINO 工具链将收敛最优识别权重导出为支持 $W=160$ 宽度的 `rec_openvino.xml` 与 `rec_openvino.bin`
- [x] 4.2 运行全量端到端评估流水线 `scripts/evaluate_and_visualize.py`，生成完整的检测（P/R/Hmean）、识别（Acc）与端到端全量命中率报告
- [x] 4.3 确认端到端目标元素命中率（E2E Key Accuracy）达到 90.0% 以上，多字符目标元素无截断，标点无空白塌陷，且 OpenVINO CPU 单图耗时稳定在 300ms 以内
