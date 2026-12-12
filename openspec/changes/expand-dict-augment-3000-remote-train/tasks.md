## 1. 新标注清洗与 226 字词表规范化扩充（含双百分号统一）

- [x] 1.1 备份 `data/OCR2/Label.txt` 与 `configs/rec/keyboard_dict.txt`，修正 `data/OCR2/Label.txt` 中残留的 4 处 PPOCRLabel 未编辑占位符（`254.png#14` 空标签→`"###"`、`323.png#41..67` 共 27 个上角标 `"待识别"`→`"###"`、`305.png#35` `"待识别"`→`"英"`、`402.png#25` `"待识别"`→`"#"`），并通过扫描脚本确认 421 张标注中 `"待识别"` 与空字符串数量降为 `0`
- [x] 1.2 更新 `scripts/build_dict.py`（从全角标点源移除 `％` `U+FF05` 仅保留半角 `%` `U+0025`，并在功能词列表中加入 `"网络"`、`"网址"`、`"常用"`、`"半角"`、`"角标"`、`"数学"`、`"下一项"`、`"确认"`、`"继续"`、`"空格"` 对应 16 个新汉字），重新生成 `configs/rec/keyboard_dict.txt` 并校验其精确包含 `226` 行唯一字符、无空行、仅含 1 个 `%`（`U+0025`）且以单个 `\n` 结尾
- [x] 1.3 升级 `scripts/verify_and_convert_annotations.py` 支持多目录批量校验（`exampledata`、`data/OCR1`、`data/OCR2`）、`"待识别"`/空标签拦截以及全角 `％`→`%` 归一化，运行校验命令确认全部 421 张真实图像（16,696 个框）达到 `0 OOV`、`0` 缺失图像

## 2. 词表变更下的训练热启动与测试/推理双向兼容

- [x] 2.1 实现预训练分类头按字符语义重映射模块（`scripts/remap_rec_pretrained_head.py` 并集成至 `tools/train_rec.py` 预加载逻辑），将 `output/rec_finetune_v2/best_accuracy`（211 字旧词表，`CTC=213`、`NRTR=216`）的 Backbone/Neck 全量参数及 210 个存量共享字符 + `Blank` + 空格的 `CTCHead`/`NRTRHead` 通道精确映射至 `./weights/PP-OCRv6_rec_v2_226dict_init`（`CTC=228`、`NRTR=231`），并通过张量对比验证存量字符权重 100% 数值对齐
- [x] 2.2 备份现有 `output/inference_v2/rec/` 至 `output/inference_v2/rec_211dict_bak/`（并写入配套旧 211 字 `keyboard_dict.txt`），升级 `tools/export_model.py` 在导出识别模型时自动将匹配的 `keyboard_dict.txt` 与动态重生成的 `special_symbol_mapping.json`（含更新后 CTC 类别总数与标点峰值恢复白名单 ID）固化至模型同目录
- [x] 2.3 升级 `tools/infer_openvino.py`、`scripts/evaluate_and_visualize.py` 与 `scripts/visualize_predictions_only.py`，增加 OpenVINO 识别输出维度 $C_{\text{model}}$ 与词表通道数（`len(dict) + 2`）强校验、同目录 `<rec_model_dir>/keyboard_dict.txt` 自动回退匹配以及评测对比中的 `％`→`%` 归一化；使用备份的旧 211 字模型在 226 字全局环境运行推理测试，验证其能自动匹配同目录 211 字词表且 30 张基准集零回归、维度强行冲突时能明确报错

## 3. 421 → 3,000 张多源数据增强合成与 V2 训练配置更新

- [x] 3.1 升级 `scripts/synthesize_keyboard_dataset.py` 支持多源模板摄取（`exampledata` 30 张 + `data/OCR1` 196 张 + `data/OCR2` 195 张，自动兼容 `.bmp`/`.jpg`/`.png` 与 `RGBA`→`BGR` 转换），扩展多字符功能键池（加入 `"网络"`、`"网址"`、`"常用"`、`"半"`、`"角标"`、`"数学"`、`"下一项"`、`"确认"`、`"继续"`、`"空格"`），在 `data/dataset_3000/` 下生成 2,579 张零旋转多尺度/色温/噪声增强大图与平衡识别切片（含 `_`/`-`/`—`/`.` 同行基线对齐切片）
- [x] 3.2 运行合成流水线构建完整 3,000 张数据集并输出统计报告，验证大图总数精确为 `3,000` 张（421 真机 + 2,579 合成）、226 字词表中零频字符数为 `0`、字体渲染 `0` 个 `.notdef` 空心方框，且分层生成 `train_det_split.txt`、`val_det_split.txt`、`train_rec_split.txt`、`val_rec_split.txt`
- [x] 3.3 更新 `configs/rec/PP-OCRv6_keyboard_finetune_v2.yml`（指向 `./weights/PP-OCRv6_rec_v2_226dict_init` 与 `data/dataset_3000/` 识别划分文件）及 `configs/det/PP-OCRv6_det_keyboard_finetune_v2.yml`（指向仓库根 `./` 与 `data/dataset_3000/` 检测划分文件，设置 `cal_metric_during_train: false` 并按 `eval_batch_step` 执行验证集评测），通过本地 1-batch dry-run 验证数据加载与 `MultiHead` 228/231 通道构建无误

## 4. 远程工作站（`<REMOTE_IP>`）迁移、3,000 图同步与 V2 顺序训练

- [x] 4.1 更新 `scripts/remote_4060.ps1`（及 `scripts/run_tiny_pipeline.py`）支持通过参数与环境变量配置目标主机与 IP，优化 `Invoke-SyncPush` 排除 `*.rar`/`*.zip` 与历史冗余合成目录、对 `data/dataset_3000/` 执行干净镜像同步，并修复 `start-train-det` 支持透传 `-Profile v2`；运行 `remote_4060.ps1 -Action ping` 与 `verify` 验证 `<REMOTE_IP>` 连通性及 8GB+ GPU 8GB CUDA 就绪
- [x] 4.2 更新 `scripts/run_sequential_training.py` 适配 `-Profile v2` 与 `output/inference_v2/` 路径，执行 `remote_4060.ps1 -Action sync-push` 将 226 字词表、226 字热启动权重、更新代码及全部 3,000 张数据集增量同步至 `<REMOTE_IP>`（`<REMOTE_PROJECT_DIR>`），验证远端数据集文件行数与图像完整性且远端 `.venv` 未被破坏
- [x] 4.3 在 `<REMOTE_IP>` 上按序启动后台 V2 识别训练（`start-train-rec -Profile v2`）与 V2 检测训练（`start-train-det -Profile v2`），监控训练收敛日志与显存状态直至两项训练完成，并执行 `sync-pull` 将 `output/rec_finetune_v2/` 与 `output/det_finetune_v2/` 最优权重及训练日志拉回本地

## 5. 新版 V2 模型导出、全链路兼容评测与交付包同步

- [x] 5.1 运行 `tools/export_model.py` 将训练完成的 V2 识别与检测最优权重导出为静态图与 OpenVINO IR 至 `output/inference_v2/`，验证 `rec_openvino.xml` 输出形状为 `[1, 20, 228]` 且同目录自动生成匹配的 226 字 `keyboard_dict.txt` 与 `special_symbol_mapping.json`
- [x] 5.2 运行 `scripts/evaluate_and_visualize.py` 与 `scripts/visualize_predictions_only.py` 对基准集（`exampledata/`）及全量 421 张真机图抽样进行端到端评估与可视化（全部 421 张真机图 + 2,579 张增强图共 3,000 张 100% 参与训练，不留剔除测试集），验证 30 张基准集端到端准确率 $\ge 95\%$、新增 16 个功能键汉字与单 `%` 键准确识别、单图 CPU 耗时 $< 300\text{ms}$
- [x] 5.3 同步更新 `configs/rec/symbol_quickref.txt` 及下游发布目录配置（`release/keyboard_ocr_openvino_cpp_bundle/` 与离线标注包配置引用），验证所有文档、词表与最新 226 字 V2 OpenVINO IR 模型完全一致
