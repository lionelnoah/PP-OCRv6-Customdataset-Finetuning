## 1. DBNet 检测训练内缩保护、后处理外扩与双内生尺度自适应重构

- [x] 1.1 修改 `ppocr/data/imaug/make_shrink_map.py`，为高长宽比或极矮标注框（$W/H \ge 1.8$ 或 $H < 22\text{px}$）提升 `shrink_ratio` 下限至 `0.78`，并在 `PyclipperOffset` 内缩为空或核心高度 $< 4\text{px}$ 时生成最小垂直厚度 $\ge 4\text{px}$ 的矩形正样本核（`gt=1, mask=2.5`），通过单测验证扁平框 `shrink_map` 非空率达 100%。
- [x] 1.2 修改 `ppocr/postprocess/db_postprocess.py` 中的 `boxes_from_bitmap`，针对水平扁平连通域（`w_rect / h_rect >= 2.0` 且 `w_rect >= 12`）放宽短边过滤门限至 `self.min_size`（3px），解除 `0.90` 低膨胀压制并注入垂直方向对称外扩补偿。
- [x] 1.3 在 `tools/infer_openvino.py`、`scripts/evaluate_and_visualize.py` 与 `scripts/visualize_predictions_only.py` 中实现双内生几何基准提取器 `_compute_keyboard_geometry`（动态计算目标区域活跃跨度 $W_{\text{kb}}, H_{\text{kb}}$、归一化相对坐标 $u(x), v(y)$、单键中位基准 $W_{\text{key}}, H_{\text{key}}$ 与缩放系数 $S = \text{clip}(H_{\text{key}}/44.0, 0.35, 3.0)$），重构 `merge_split_zhongying_boxes`、`normalize_keycap_boxes` 与 `filter_keycap_superscripts_and_noise`，彻底消除所有 `1127×1127` 硬编码像素常数。
- [x] 1.4 在重构后的 `normalize_keycap_boxes` 中补齐 `_`、`—`、`——` 的键帽几何对齐规则并放宽 `…` 的宽度触发条件至 `px(32)`；在 `filter_keycap_superscripts_and_noise` 中新增首行标准目标元素上方（$cy < Y_{\text{row1}} - 0.75 H_{\text{row1}}$）的非目标工具栏图标过滤规则（仅保留右侧 $u(cx) \ge 0.85$ 的收起键 `∨`/`✕`）。

## 2. 同行键帽基线对齐裁剪（Crop-to-Rec Bridge）、行相对偏移校准与可视化修复

- [x] 2.1 在 `scripts/evaluate_and_visualize.py`、`scripts/visualize_predictions_only.py` 与 `tools/infer_openvino.py` 中实现基于同行中位垂直中心 $Y_{\text{row}}$ 的尺度自适应基线对齐上下文裁剪（当 $W/H \ge 1.8$ 或 $H < \text{px}(30)$ 时，将裁剪窗口上下界对齐至 $[Y_{\text{row}} - 0.5 H_{\text{ctx}}, Y_{\text{row}} + 0.5 H_{\text{ctx}}]$，$H_{\text{ctx}} \in [\text{px}(36), \text{px}(50)]$），确保 `_` 与 `.` 在识别切片中保持下半区基线、`-` 与 `—` 保持垂直居中。
- [x] 2.2 在识别解码后处理中增加结合同行相对垂直偏移 $\Delta y_{\text{row}} = cy_{\text{ink}} - Y_{\text{row}}$、切片内垂直重心及水平有效跨度比的几何先验校准逻辑，精确解耦 `{"-", "_", "—", "——"}` 与 `{".", "·"}`。
- [x] 2.3 修复 `scripts/evaluate_and_visualize.py`（`draw_visual_result`）、`scripts/visualize_predictions_only.py` 与 `tools/infer_openvino.py`（`draw_pure_predictions`）中绿色/橙色预测标签的文字垂直偏移计算（补偿 `font.getbbox(ch)[1]` 并在 `th` 高度内垂直居中），解决 `_` 与 `␣` 在可视化标签框中底部截断呈“空绿框”的问题。

## 3. 合成与实测数据集极扁平符号基线净化与精确几何建模

- [x] 3.1 修改 `scripts/synthesize_keyboard_dataset.py` 中的实测标注切片提取逻辑，对真实图像中的 `_`、`-`、`—`、`——`、`.`、`·` 采用同行键帽基线对齐窗口裁剪识别训练样本（`train_rec.txt`），消除紧贴笔迹裁剪导致 `'_'` 在训练切片中垂直居中的脏数据偏置。
- [x] 3.2 修改 `scripts/synthesize_keyboard_dataset.py` 中的 `inpaint_and_render_key`，将 `_` 的垂直下沉偏移调整为 `0.24 ~ 0.30 box_h`，严格约束 `-`（`0.24~0.35 box_w` 且禁用 `stroke_width=1` 增粗）、`_`（`0.45~0.60 box_w`）、`—`（`0.68~0.82 box_w`）、`——`（`0.84~0.94 box_w`）的水平跨度比例，修正紧缩检测框 `pts_det` 的中心对齐逻辑并重新生成训练/验证集。

## 4. V2 模型专项微调、OpenVINO 导出与多尺度端到端实测验证

- [x] 4.1 仅针对 **V2 模型**（`output/det_finetune_v2` 与 `output/rec_finetune_v2`）基于更新后的数据集执行微调，并将最优权重导出为 OpenVINO IR 模型至 `output/inference_v2/det` 与 `output/inference_v2/rec`（基线 V1 模型 `output/inference/` 与轻量 Tiny 模型 `output/inference_tiny/` 不再更新）。
- [x] 4.2 使用 V2 模型（`output/inference_v2/`）在 30 张实测基准集、新增 `1024x662` 符号目标区域实测图以及缩放测试图（`0.6x`、`1.0x`、`1.5x`）上执行端到端盲测评估与可视化，验证 `_`、`-`、`—`、`——`、`…`、`.` 实现 100% 检出召回（$\text{IoU} \ge 0.65$）与 100% 识别准确率，跨尺度底行空格合并、麦克风过滤及中英合并零偏差，且全局 E2E 准确率 $\ge 97.5\%$、单图 CPU 耗时 $< 300\text{ms}$。
