## Context

当前垂类屏幕字符界面 OCR 流水线采用 DBNet（`PPLCNetV4` + `RepLKFPN`）文本检测与 PP-OCRv6（`PPLCNetV4` + `SVTR` + `CTC`，输入尺寸 `[3, 48, 160]`）两阶段级联架构（背景详见 `proposal.md - Why` 与 `specs/keyboard-recognition-training/spec.md`）。根据项目演进决策，后续所有评估、优化与模型导出**仅针对 V2 主力模型（`output/inference_v2/`，对应 `output/det_finetune_v2` 与 `output/rec_finetune_v2`）**，基线 V1 模型（`output/inference/`）及轻量 Tiny 模型（`output/inference_tiny/`）不再进行维护与优化。

在 30 张实测基准集与新增 `1024x662` 标准符号实测图的联合诊断中，V2 模型及现有推理后处理流水线暴露出六处关键问题：
1. **DBNet 训练内缩垂直坍塌**：`ppocr/data/imaug/make_shrink_map.py` 采用 Vatti 各向同性多边形内缩公式 $D = \frac{W \cdot H (1 - r^2)}{2(W + H)}$。当 $W \gg H$ 时，$D \approx 0.5 H (1 - r^2)$，上下边缘同时内缩 $D$ 后垂直核高度仅剩 $H \cdot r^2$，极易触发 `shrunk == []` 导致样本被置为 `ignore_tags[i] = True`（`mask = 0`），或仅剩 $1\sim2\text{px}$ 细线导致检测概率峰值偏低。
2. **DBPostProcess 短边过滤与垂直外扩不足**：`ppocr/postprocess/db_postprocess.py` 在 `boxes_from_bitmap` 中硬编码了 `sside < self.min_size + 2`（即 $800\times800$ 特征图上短边 $< 5\text{px}$ 直接丢弃），且各向同性 `unclip` 的外扩量受限于极小的预测核短边 $H'$，导致扁平符号预测框垂直高度偏小（如 `11.png` 中 `…` 的 IoU 跌至 `0.419` 漏检，`29.png` 中 `…` IoU 为 `0.558` 漏检，`-` 在多张图上 IoU 处于 `0.590~0.598` 临界边缘），同时 `normalize_keycap_boxes` 仅处理了 `{"*", "-"}` 而遗漏了 `_`、`—`、`——`。
3. **单框裁剪（Single-Box Crop）导致同行垂直基线丢失**：在 `1024x662` 实测图第 2 行（同行键帽中心中位数 $Y_{\text{row}} = 340.0$，标准高度 $H_{\text{row}} = 50\text{px}$）中：
   - `_` 笔迹为 `20x3px`，位于 `y = 356.0`（比同行中心下沉 **`+16.0px`**），但 DBNet 预测框紧跟笔迹下移至 `y = [336..372]`（框中心 `354.0`），导致 `_` 在自身裁剪框内部反而处于垂直中心（`rel_y = 0.55`）；
   - `-` 笔迹为 `16x3px`，位于 `y = 340.0`（与同行中心偏移 **`0.0px`**）；
   - 第 4 行（$Y_{\text{row}} = 597.5$）句号 `.` 笔迹为 `4x4px`，位于 `y = 602.5`（偏下 `+5.0px`），但紧贴 `.` 的 DBNet 框 `y = [590..627]` 将黑点置于裁剪框正中央，导致 V2 将底部句号 `.` 误识别为居中中圆点 `'·'`（置信度 `1.0000`）。实测验证表明，一旦将 `.` 的裁剪窗口垂直对齐至同行基线 `y = [575..625]`，V2 无需重训即可立即以 **`0.9999` 置信度正确识别为 `'.'`**。
4. **数据集真实切片与合成样本基线混叠**：在现有 `train_rec_split.txt` 的 106 张 `'_'` 样本中，部分紧贴笔迹裁剪的真实样本笔迹位于切片垂直中心（`ink_rel_y` 低至 `0.40`），且 `scripts/synthesize_keyboard_dataset.py` 中 `_` 下移量偏小（`0.14 * box_h`）、`pts_det` 未跟随下移后的字形中心，导致识别模型在面对居中的水平短横线时也强烈偏向预测 `'_'`。
5. **顶部工具栏非目标图标误检与可视化标签底部截断**：
   - 在裁切掉画面顶部栏的目标图（如 `1024x662` 实测图）中，首行全宽目标元素（Row 1, `y ≈ 211`, 10 个数字键）上方的工具栏图标（`y ≈ 104`）未被 `filter_keycap_superscripts_and_noise` 拦截，产生 3 处非目标误检（四宫格菜单→`'8'`、笑脸→`'©'`、光标→`'T'`）；
   - 在 `draw_visual_result` 与 `draw_pure_predictions` 中，`font_msyh.getbbox("_")` 返回 `(0, 16, 7, 20)`、`font_symbol.getbbox("␣")` 返回 `(0, 17, 12, 20)`，而绿色标签背景框高度仅为 `16px`（`[tag_y - 2, tag_y + 16]`），直接绘制 `draw.text((cur_x, tag_y), ch)` 导致 `_` 和 `␣` 的像素全部落在 `tag_y + 16..20`（绿框外部下方），在可视化图上呈现“空绿框”假象。
6. **后处理函数硬编码 `1127×1127` 像素常数导致跨尺度失效**：
   - 在 `merge_split_zhongying_boxes`、`normalize_keycap_boxes`、`filter_keycap_superscripts_and_noise` 中，耦合了针对 `1127×1127` 分辨率调优的固定像素阈值（如空格断片合并区间 `480 <= x0 and x1 <= 700`、左逗号 `280 <= x0 <= 460`、右句号 `660 <= x0 <= 820`、单断片回退坐标 `500~685 / 502~631`、底行空格麦克风过滤区间 `420 <= cxi <= 680`、中英合并间距 `x_gap <= 10, union_w <= 100`、底行 `A/B/C` 坐标 `y0 >= 790`、角标间距 `v_gap <= 24/30` 等）。当真实测试环境中目标区域裁剪框变窄、变宽、分辨率缩放或水平未居中时，上述硬编码阈值会出现系统性偏差。

## Goals / Non-Goals

**Goals:**
- **仅针对 V2 模型（`output/inference_v2/`）实现极扁平符号 100% 检出召回**：在 30 张实测基准集与新增 `1024x662` 实测图上实现 `_`、`-`、`—`、`——`、`…` **100% 检出召回**，且检出框平均 IoU 提升至 $\ge 0.72$（最低单框 IoU $\ge 0.65$）。
- **实现 V2 模型对 `_`、`-`、`—`、`——` 及 `.` vs `'·'` 的 100% 零混淆识别**：通过同行基线对齐裁剪、数据集基线净化与行相对垂直偏移（$\Delta y_{\text{row}}$）联合校准，彻底消除 `-` 误判为 `_` 以及底部 `.` 误判为 `'·'` 的问题。
- **实现后处理几何常数全量相对化与跨尺度自适应**：彻底消除 `merge_split_zhongying_boxes`、`normalize_keycap_boxes`、`filter_keycap_superscripts_and_noise` 中的硬编码像素常数，确保在 `1127×1127` 基准集零回归的同时，无缝适配任意宽高裁剪与缩放目标图。
- **消除首行上方工具栏图标误检并修复可视化标签截断**：过滤首行全宽目标区域上方的非目标工具栏图标（保留右上角收起键 `∨`/`✕`），修复 `_` 与 `␣` 在绿色预测标签框中的垂直居中渲染，维持单图 OpenVINO CPU 端到端耗时 $< 300\text{ms}$。

**Non-Goals:**
- **不对基线 V1 模型（`output/inference/`）及轻量级 Tiny 模型（`output/inference_tiny/`）进行任何评估、微调或导出更新**。
- 不引入额外的二阶段独立分类器或高开销视觉 Transformer 模型。
- 不修改现有 211 字符词表 `configs/rec/keyboard_dict.txt` 的字符集顺序与编码。

## Decisions

### 1. DBNet 训练端：高长宽比多边形自适应内缩与最小垂直核保护
- **决策内容**：在 `ppocr/data/imaug/make_shrink_map.py` 的 Pass 2 中，针对高长宽比或极矮有效标注框（满足 `width / max(height, 1.0) >= 1.8` 或 `height < 22`）：
  1. 将 `shrink_ratio` 下限由 `0.65` 提升至 `0.78`；
  2. 若 `PyclipperOffset` 内缩后的多边形垂直高度 $< 4\text{px}$ 或 `shrunk == []`，不再将其丢弃为 `mask = 0`，而是直接基于原多边形生成水平内缩 $15\%$、垂直保留至少 $\max(4\text{px}, 0.55 H)$ 的矩形核心带（赋权 `gt = 1, mask = 2.5`）。
- **技术考量**：保证 `_`、`-`、`—` 在经过随机缩放（`0.5x ~ 2.0x`）后依然在 `shrink_map` 上拥有至少 $4\text{px}$ 宽的强监督正样本响应带，从源头杜绝扁平符号响应弱导致的实测漏检。

### 2. DBNet 后处理、首行工具栏拓扑滤波与可视化基线修复
- **决策内容**：
  1. 在 `ppocr/postprocess/db_postprocess.py`（`boxes_from_bitmap`）中：
     - 当连通域外接矩形呈现明显水平扁平特征（`w_rect / max(h_rect, 1.0) >= 2.0` 且 `w_rect >= 12`）时，将后处理最小短边放行门限由 `self.min_size + 2`（5px）放宽至 `self.min_size`（3px）；
     - 对水平扁平框（`w_rect / max(h_rect, 1.0) >= 2.2` 且 `h_rect < 22`）解除 `min(self.unclip_ratio, 0.90)` 的压制，并在外扩后赋予垂直方向对称补偿。
  2. 在 `filter_keycap_superscripts_and_noise` 中新增**首行上方工具栏非目标图标过滤规则**：
     - 聚类定位首行标准目标区域行（包含 $\ge 8$ 个目标元素的最顶行，记其中位垂直中心为 $Y_{\text{row1}}$、中位高度为 $H_{\text{row1}}$）；
     - 对位于首行显著上方（$cy < Y_{\text{row1}} - 0.75 H_{\text{row1}}$）的稀疏行（目标元素数 $\le 6$），仅保留位于目标区域最右侧区域（归一化横坐标 $u(cx) \ge 0.85$）的收起/关闭键（`∨`、`✕`），直接滤除左侧与中部的工具栏图标（如四宫格菜单、表情笑脸、光标、麦克风）。
  3. 在可视化函数 `draw_visual_result` 与 `draw_pure_predictions` 中：
     - 绘制绿色/橙色标签文字时，读取 `bbox = f.getbbox(ch)`，计算真实字形高度 `ch_h = bbox[3] - bbox[1]`，将绘制纵坐标修正为 `draw_y = tag_y - bbox[1] + max(0, (th - ch_h) // 2)`，确保 `_` 与 `␣` 在绿色标签胶囊框内精确垂直居中。

### 3. 后处理几何常数全量相对化：双内生几何基准体系（Dual Intrinsic Reference Frame）
- **决策内容**：在 `tools/infer_openvino.py`、`scripts/evaluate_and_visualize.py` 与 `scripts/visualize_predictions_only.py` 中新增统一的内生几何基准提取器 `_compute_keyboard_geometry(preds)`，从当前帧有效预测框实时计算两套自适应参考量：
  1. **全局目标区域有效包围盒与归一化坐标**：
     - $X_{\min} = \min_i x_{i,0},\; X_{\max} = \max_i x_{i,1},\; W_{\text{kb}} = \max(1.0, X_{\max} - X_{\min})$
     - $Y_{\min} = \min_i y_{i,0},\; Y_{\max} = \max_i y_{i,1},\; H_{\text{kb}} = \max(1.0, Y_{\max} - Y_{\min})$
     - 任意点相对横坐标 $u(x) = \frac{x - X_{\min}}{W_{\text{kb}}} \in [0, 1]$，相对纵坐标 $v(y) = \frac{y - Y_{\min}}{H_{\text{kb}}} \in [0, 1]$。
  2. **局部单键尺寸基准与缩放因子 $S$**：
     - 筛选常规单字符候选框（字符长度 1 且排除超宽空格键与极扁细线），取中位数得单键基准宽度 $W_{\text{key}}$ 与基准高度 $H_{\text{key}}$（在 `1127×1127` 基准图上 $W_{\text{key,ref}} \approx 38\text{px}, H_{\text{key,ref}} \approx 44\text{px}$）；
     - 定义尺度因子 $S = \text{clip}(H_{\text{key}} / 44.0,\; 0.35,\; 3.0)$ 及像素缩放函数 `px(val) = max(3, int(round(val * S)))`。
  3. **三大后处理函数全量去硬编码映射**：
     - **`merge_split_zhongying_boxes`**：
       - 垂直拆分合并：`x_overlap >= 0.55`、`y_gap <= 0.30 * H_key`（原 `12`）、`union_h <= 2.50 * H_key`（原 `110`）、`union_w <= 2.65 * W_key`（原 `105`）；
       - 水平拆分合并：`y_overlap >= 0.55`、`x_gap <= 0.30 * W_key`（原 `10`）、`union_w <= 2.60 * W_key`（原 `100`）、`union_h <= 2.30 * H_key`（原 `100`）。
     - **`normalize_keycap_boxes`**：
       - 底行判定：`y0 >= max_y1 - 1.65 * H_key`（原 `max_y1 - 80 / 65`）；
       - 底行左逗号/右句号锚点：左逗号 $u(x_0) \in [0.22, 0.44]$（原 `280~460`），右句号 $u(x_0) \in [0.56, 0.78]$（原 `660~820`）；
       - 空格断片水平区间：若同时检出左逗号与右句号，直接锚定在 $[x_{1,\text{comma}}, x_{0,\text{period}}]$ 之间；否则使用 $u(x_0) \ge 0.40$ 且 $u(x_1) \le 0.66$（原 `480~700`），断片尺寸 `h <= 1.05 * H_key`（原 `42`）、`w <= 2.60 * W_key`（原 `110`）；
       - 单断片空格回退：当 `(x1 - x0) < 1.40 * W_key` 时，按左右邻键间距 $\Delta X_{\text{cp}} = x_{0,\text{period}} - x_{1,\text{comma}}$ 比例计算 `mx0 = max(X_min + int(0.42 * W_kb), left_comma_x1 + int(0.24 * ΔX_cp))`、`mx1 = min(X_min + int(0.64 * W_kb), right_period_x0 - int(0.22 * ΔX_cp))`，若 `mx1 - mx0 < 2.50 * W_key` 则回退至 `[X_min + int(0.425 * W_kb), X_min + int(0.550 * W_kb)]`；
       - 字符尺寸恢复/收敛：所有目标宽高常数（`∨`: `48×38`，`*`/`-`: `38×38`，`_`: `46×34`，`—`/`——`: 高度 `34`，`…`: 宽度触发 `px(32)`、目标高度 `px(48)`，`,`/`。`: `32×32`，`"`: `38×38`，`|`: 高度 `62`，底行 `A/B/C`: $v(y_0) \ge 0.68$ 且 `38×40`）全部通过 `px(val)` 随尺度 $S$ 动态缩放。
     - **`filter_keycap_superscripts_and_noise`**：
       - 顶部 `'O'` 键存在性：$v(cy_k) \le 0.45$（原 `boxes[k][1] < 520`）；
       - 底行空格中央麦克风噪点：`yi0 >= max_y1 - 3.0 * H_key`（原 `max_y1 - 140`）且 $u(cx_i) \in [0.35, 0.63]$（原 `420 <= cxi <= 680`）；
       - Rule A（同键帽上方角标）：宽空格键 `wj >= 2.30 * W_key`（原 `105`）、`-0.35 * H_key <= v_gap <= 0.42 * H_key`（原 `-15~18`）；普通键 `max_v_gap = (0.68 if (hi <= hj * 0.68 and wi <= wj * 0.80) else 0.55) * H_key`（原 `30/24`）、水平容差 `abs(cxi - cxj) <= max(wj, px(42)) * 0.75`；
       - Rule B（九宫格数字下方字母）：`-0.25 * H_key <= v_gap_below <= 0.58 * H_key`（原 `-10~25`）。

### 4. 检测至识别桥接（Crop-to-Rec Bridge）：同行键帽基线对齐裁剪（Row-Baseline Aligned Context Crop）
- **决策内容**：
  1. 在推理流水线完成 DBNet 候选框提取后，先按垂直中心 $cy$ 对候选框做一维行聚类（行内 $|\Delta cy| \le 0.45 H_{\text{key}}$），计算每一行的同行键帽中位垂直中心 $Y_{\text{row}}$ 与中位高度 $H_{\text{row}}$（仅统计行内高度正常 $H \ge \text{px}(30)$ 的常规键帽；若同行有效常规键帽 $< 3$ 个，则回退使用框自身中心 $cy_{\text{box}}$）。
  2. 当检测框满足扁平或极矮条件（`w_box / max(h_box, 1) >= 1.8` 或 `h_box < px(30)`）时，在裁剪进识别模型前，以同行基线中心 $Y_{\text{row}}$ 为锚点构造垂直采样窗口 $[Y_{\text{row}} - 0.5 H_{\text{ctx}}, Y_{\text{row}} + 0.5 H_{\text{ctx}}]$（其中 $H_{\text{ctx}} = \text{clip}(H_{\text{row}}, \text{px}(36), \text{px}(50))$，并确保完整包络原检测框上下界），同时对过窄的小标点框（如 `.`、`,`，`w_box < px(28)`）适度水平对称扩展至 $\ge \text{px}(32)$。

### 5. 数据集基线净化与 CTC 行相对垂直偏移（$\Delta y_{\text{row}}$）解码校准
- **决策内容**：
  1. 在 `scripts/synthesize_keyboard_dataset.py` 中：
     - **真实样本切片基线对齐净化**：在将 `exampledata/` 实测标注转换为 `train_rec.txt` 切片时，对 `transcription in {"_", "-", "—", "——", ".", "·"}` 的样本同样引入同行键帽中心 $Y_{\text{row}}$ 垂直窗口对齐，确保所有真实 `'_'` 与 `'.'` 训练切片中的笔画严格位于下半区（消除原本 `ink_rel_y ≈ 0.40~0.55` 的居中 `'_'` 脏切片）；
     - **合成样本精确几何建模**：将 `_` 垂直下沉偏移设为 `ty += box_h * random.uniform(0.24, 0.30)`、宽度设为 `0.45 ~ 0.60 box_w`；将 `-` 严格垂直居中（`ty = cy`）、宽度设为 `0.24 ~ 0.35 box_w` 且禁用 `stroke_width=1` 增粗；将 `—` 与 `——` 严格垂直居中、宽度分别设为 `0.68 ~ 0.82 box_w` 与 `0.84 ~ 0.94 box_w`；紧缩检测框 `pts_det` 的中心跟随字形实际垂直中心，但识别切片统一从完整键帽窗口裁剪。
  2. 在 `decode_ctc` / 识别后处理中引入**行相对垂直偏移（$\Delta y_{\text{row}} = cy_{\text{ink}} - Y_{\text{row}}$）与水平跨度比联合校准**：
     - 当预测结果为 `{"-", "_", "—", "——"}` 时，提取切片内前景笔画像素的真实原图纵坐标重心 $cy_{\text{ink}}$ 与水平有效跨度 $w_{\text{ink}}$（归一化跨度比 $r_w = w_{\text{ink}} / W_{\text{key}}$）：
       - 若 $\Delta y_{\text{row}} \ge +0.16 H_{\text{row}}$（或无同行参照时切片内相对垂直重心 $y_{\text{rel}} \ge 0.64$），判定为底部下划线 `'_'`；
       - 若 $|\Delta y_{\text{row}}| \le 0.12 H_{\text{row}}$（居中水平线）：当 $r_w < 0.42$ 时校准为短横线 `'-'`，当 $0.42 \le r_w < 0.82$ 时校准为单破折号 `'—'`，当 $r_w \ge 0.82$ 时校准为 `'——'`；
     - 当预测结果为 `{".", "·"}` 且笔迹为极小圆点（$w_{\text{ink}} \le \text{px}(10), h_{\text{ink}} \le \text{px}(10)$）时：若 $\Delta y_{\text{row}} \ge +0.06 H_{\text{row}}$（或位于底部空格行），校准为句号 `'.'`；若 $|\Delta y_{\text{row}}| < 0.05 H_{\text{row}}$ 且非底部空格行，保留 `'·'`。

## Risks / Trade-offs

- **[风险 1] 同行聚类或内生基准在极端单键裁剪图（全图仅 1~2 个目标元素）上缺乏统计样本** → **缓解措施**：当全图检出目标元素数 $< 4$ 时，`$W_{\text{key}}, H_{\text{key}}$` 自动回退至当前检出框尺寸中位数（或默认值 `38×44`），且同行聚类在同行目标元素 $< 3$ 时自动回退至单框对称扩展，确保极端局部特写下不崩溃。
- **[风险 2] 放宽扁平连通域短边过滤门限可能引入水平分割线噪点** → **缓解措施**：仅对满足 `box_thresh >= 0.45` 且通过 CTC 识别置信度门限（$\text{confidence} \ge 0.50$）的候选框放行，分割线因无有效字符峰值会被识别端直接过滤。

## Migration Plan

1. **代码更新**：依次更新 `ppocr/data/imaug/make_shrink_map.py`、`ppocr/postprocess/db_postprocess.py`、`scripts/synthesize_keyboard_dataset.py`、`scripts/evaluate_and_visualize.py`、`scripts/visualize_predictions_only.py` 与 `tools/infer_openvino.py`（默认模型路径与评估脚本统一指向 `output/inference_v2/`，后处理函数全面切换为双内生几何基准）。
2. **数据合成与 V2 模型微调导出**：重新生成包含同行基线对齐实测切片与精确扁平符号几何分布的训练数据集，仅对 **V2 检测模型（`output/det_finetune_v2`）与 V2 识别模型（`output/rec_finetune_v2`）** 进行微调，并导出 OpenVINO IR 至 `output/inference_v2/det` 与 `output/inference_v2/rec`。
3. **闭环验证**：在 30 张实测基准集、新增 `1024x662` 符号目标区域实测图以及多尺度缩放（`0.6x`、`1.0x`、`1.5x`）测试上对 V2 模型运行端到端盲测评估与可视化验证，确认 `_`、`-`、`—`、`——`、`…`、`.` 100% 检出且 100% 准确识别，跨尺度空格合并、中英合并及噪点过滤零偏差。
