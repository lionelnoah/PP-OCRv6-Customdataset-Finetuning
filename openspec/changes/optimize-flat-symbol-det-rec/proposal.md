## Why

在标准垂类屏幕字符界面的实测相机图像推理（含 30 张基准集及新增 `1024x662` 符号目标区域实测图）中，针对 **V2 主力模型（`output/inference_v2/`）** 的诊断暴露出极扁平水平符号（`_` 下划线、`-` 短横线/连字符、`—` 破折号、`——` 双破折号、`…` 省略号）、同排底部基线标点（`.` 句号）以及后处理跨尺度泛化的五类核心问题：
1. **DBNet 检测阶段扁平核退化与边界框偏紧**：由于笔画面积占比极小、长宽比悬殊（$W \gg H$），各向同性多边形内缩（Vatti Shrinking）易造成概率核垂直坍塌，后处理短边过滤与垂直外扩不足导致 `…` 漏检（`11.png` IoU=0.419、`29.png` IoU=0.558）及 `-` 处于 IoU 匹配临界线（`0.590~0.598`）；
2. **裁剪桥接端（Crop-to-Rec Bridge）同行基线丢失与形态同质化**：DBNet 紧贴笔画输出检测框（例如 `1024x662` 实测图中 `_` 笔画位于 `y=356`、低于同行中心 `Y_row=340` 达 `+16px`，但 DBNet 框跟随下移至 `y=[336..372]`；底部 `.` 位于 `y=602.5`、低于同行中心 `Y_row=597.5`），导致单框裁剪后 `_` 与 `.` 在切片内部反而接近垂直居中；叠加 `RecResizeImg`（`H=48`）缩放后，`-`、`_`、`—` 被拉伸为同质化黑条，`.` 被误判为居中中圆点 `'·'`；
3. **合成与实测切片基线分布混叠**：真实数据集中部分紧贴 `_` 的裁剪片笔迹处于垂直中心（`rel_y ≈ 0.40~0.55`），且合成数据中 `_` 下沉偏移不足、`pts_det` 未跟随字形下移，导致识别模型将居中的 `-` 也高置信度偏向 `'_'`；
4. **顶部工具栏非目标图标误检与可视化标签基线截断**：局部裁切目标图顶部工具栏图标（四宫格菜单、笑脸、光标）易被误检为 `'8'`、`'@'`/`'©'`、`'T'`；同时可视化绘制函数未补偿 `font.getbbox(ch)[1]` 顶部偏移，导致 `_` 与 `␣` 被画在绿色标签背景框下方而呈现“空绿框”假象；
5. **后处理函数硬编码 `1127×1127` 绝对像素常数导致跨尺度失准**：`merge_split_zhongying_boxes`、`normalize_keycap_boxes`、`filter_keycap_superscripts_and_noise` 中存在大量针对离线 `1127×1127` 样本调优的硬编码像素常数（如空格断片合并区间 `480 <= x0 and x1 <= 700`、左逗号 `280 <= x0 <= 460`、右句号 `660 <= x0 <= 820`、空格中央麦克风过滤区间 `420 <= cxi <= 680`、中英合并间距 `x_gap <= 10, union_w <= 100`、底行坐标 `y0 >= 790` 等），在真实测试环境中当目标区域裁剪框宽度或分辨率变化时，极易引发空格断片漏合、麦克风噪点漏滤、中英拆分合并失效与键帽整形偏差。

本变更立项仅针对 **V2 模型（`output/inference_v2/`）** 构建从检测内缩/外扩、同行基线对齐裁剪、合成/实测数据基线净化、行相对偏移解码校准、**后处理双内生尺度自适应重构**到拓扑滤波与可视化修复的完整闭环（基线 V1 模型 `output/inference/` 与轻量 Tiny 模型 `output/inference_tiny/` 不再纳入评估与优化范围）。

## What Changes

- **明确模型评估与优化边界（仅限 V2 模型）**：
  - 后续所有检测/识别算法优化、模型微调、OpenVINO IR 导出及基准评测均**严格限定于 V2 模型（`output/inference_v2/`，对应 `output/det_finetune_v2` 与 `output/rec_finetune_v2`）**；基线 V1 模型（`output/inference/`）与轻量级 Tiny 模型（`output/inference_tiny/`）不再进行优化或更新。
- **DBNet 检测训练与后处理极扁平符号专项保护**：
  - 在 `ppocr/data/imaug/make_shrink_map.py` 中引入高长宽比扁平框（$W/H \ge 1.8$ 或短边 $H < 22\text{px}$）自适应内缩保护机制（提升 `shrink_ratio` 下限至 `0.78` 并保障最小垂直核厚度 $\ge 4\text{px}$），防止训练阶段 `_`、`-`、`—` 概率核垂直坍塌；
  - 在 `ppocr/postprocess/db_postprocess.py` 中放宽水平扁平连通域的短边过滤门限至 `self.min_size`（3px），解除低膨胀压制并引入垂直方向外扩补偿；
  - 在 `normalize_keycap_boxes` 中完整覆盖 `-`、`_`、`—`、`——`、`…` 的键帽几何对齐，并在 `filter_keycap_superscripts_and_noise` 中新增首行上方非目标工具栏图标拓扑过滤（仅保留右上角收起键 `∨`/`✕`）。
- **后处理几何常数全量相对化与双内生尺度自适应重构**：
  - 在 `tools/infer_openvino.py`、`scripts/evaluate_and_visualize.py` 与 `scripts/visualize_predictions_only.py` 中构建**双内生几何基准（Dual Intrinsic Reference Frame）**：实时从当前帧候选框自标定**全局目标区域有效跨度** $(X_{\min}, X_{\max}, Y_{\min}, Y_{\max}, W_{\text{kb}}, H_{\text{kb}})$、归一化相对横坐标 $u(x) = (x - X_{\min}) / W_{\text{kb}}$，以及**局部单键中位尺寸** $(W_{\text{key}}, H_{\text{key}})$ 与尺度缩放系数 $S = \text{clip}(H_{\text{key}} / 44.0, 0.35, 3.0)$；
  - 将 `merge_split_zhongying_boxes`（中英拆分合并）、`normalize_keycap_boxes`（底行空格断片合并与邻键锚定、键帽尺寸整形）和 `filter_keycap_superscripts_and_noise`（底行空格麦克风过滤、主字符上方角标过滤、九宫格数字下方副标签过滤）中的所有 `1127×1127` 硬编码像素阈值全量替换为基于 $u(x)$、$(W_{\text{key}}, H_{\text{key}})$ 和 $S$ 的相对比例。
- **检测至识别桥接端（Crop-to-Rec Bridge）同行键帽基线对齐裁剪**：
  - 在目标元素裁剪与识别预处理前，针对扁平或矮小检测框（$W/H \ge 1.8$ 或 $H < 30\text{px} \cdot S$），利用同行检测框的中位垂直中心 $Y_{\text{row}}$ 对齐裁剪窗口上下边界（无同行参照时回退至对称上下文扩展），保留键帽级垂直上下文高度，确保 `_` 与 `.` 在切片中真实定位于下半区、`-` 与 `—` 定位于垂直中心，并消除 `RecResizeImg`（$H=48$）引发的水平拉伸失真。
- **合成与实测数据集极扁平符号精确几何建模**：
  - 在 `scripts/synthesize_keyboard_dataset.py` 中重构 `_`、`-`、`—`、`——` 的渲染基线偏移（`_` 严格下沉至键帽底部 $+0.24\sim0.30 H_{\text{box}}$，`-` 与 `—` 严格垂直居中）与非重叠水平跨度比例约束，修正紧缩检测框 `pts_det` 的中心对齐，并在提取真实样本识别切片（`train_rec.txt`）时对 `_`、`-`、`.` 执行同行基线对齐裁剪，消除居中 `_` 脏样本导致的分类器偏置。
- **CTC 行相对垂直偏移（$\Delta y_{\text{row}}$）与跨度联合校准及可视化修复**：
  - 在识别后处理中结合检测框相对同行中位线的垂直偏移 $\Delta y_{\text{row}} = cy_{\text{ink}} - Y_{\text{row}}$ 与切片内笔画水平跨度比，精确解耦 `-`、`_`、`—`、`——` 以及底部句号 `.` 与中圆点 `'·'`；
  - 修复可视化标签绘制函数中 `font.getbbox(ch)[1]` 导致的低基线字符（`_`、`␣`）溢出绿框底部的截断缺陷。

## Capabilities

### New Capabilities
<!-- None -->

### Modified Capabilities
- `keyboard-recognition-training`: 扩展 `DB Text Detection Tuning and Fine-Tuning`、`Keyboard Dataset Preparation and Camera Simulation`、`CTC Non-Blank Peak Recovery Decoding` 并新增 `Context-Preserving Flat Symbol Crop-to-Recognition Bridge`，明确仅针对 V2 模型规范极扁平符号（`_`、`-`、`—`、`——`、`…`）及同行底部标点（`.`）的检测保护、后处理双内生尺度自适应重构、同行基线对齐裁剪、合成几何约束、行相对垂直偏移校准与可视化基线对齐。

## Impact

- **检测模块**：`ppocr/data/imaug/make_shrink_map.py`、`ppocr/postprocess/db_postprocess.py`、`configs/det/PP-OCRv6_det_keyboard.yml`
- **数据合成与清洗模块**：`scripts/synthesize_keyboard_dataset.py`
- **推理与评估流水线**：`scripts/evaluate_and_visualize.py`、`scripts/visualize_predictions_only.py`、`tools/infer_openvino.py`
- **模型产物**：重新合成数据并微调导出后的 **V2 OpenVINO 检测与识别 IR 模型（仅更新 `output/inference_v2/`）**，保持单图 CPU 推理耗时 $< 300\text{ms}$。
