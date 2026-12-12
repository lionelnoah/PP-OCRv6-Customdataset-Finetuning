## Context

项目当前已拥有三批真实密集字符界面标注数据：
1. `exampledata/`：30 张（`.png`，`1127×1127` 为主，共 1,319 个框，同时作为 30 图 Golden 基准评测集）；
2. `data/OCR1/`：196 张（含 136 张 `.bmp`、44 张 `.jpg`、16 张 `.png`，包含 `568×340` ~ `712×500` 紧凑目标区域局部裁切图及 4 通道 `RGBA` 图像，共 6,601 个框）；
3. `data/OCR2/`：195 张（`.png`，`1099×1099` ~ `1423×1423` 全画幅相机图，共 8,776 个框）。

三批合计 **421 张真实标注图像（16,696 个标注框）**。结合 `proposal.md - Why` 的目标，工程落地需解决五个核心技术问题：
1. **OOV 与标注异常精确分离**：全量扫描发现 19 个不在现有 211 字词表中的字符，其中 16 个为真实密集字符界面功能键/分类栏汉字，另 3 个（`待`、`识`、`别`）来自 `data/OCR2/Label.txt` 中 4 张图残留的 PPOCRLabel 未编辑默认占位符 `"待识别"`（29 处）及 1 处空字符串 `""`；
2. **双百分号根因与去重决策**：现有 `configs/rec/keyboard_dict.txt` 第 5 行是 ASCII 半角 `%`（`U+0025`），第 141 行是全角 `％`（`U+FF05`）；421 张真机图中 `%` 出现 109 次而 `％` 出现 0 次；
3. **词表变更引发的训练冷启动退化与推理错位风险**：`ppocr/utils/save_load.py` 在 `out_channels` 变化时会直接丢弃 `CTCHead.fc` 与 `NRTRHead` 整层参数；推理端若混用 211 字旧模型（`C=213`）与 226 字新词表（`C=228`），第 141 行之后的所有类别索引将整体偏移错乱；
4. **421 → 3,000 张大规模多源合成的数据组织与 I/O 效率**：2,579 张合成大图若按未压缩全画幅 PNG 存储将超过 3.8GB，且 `data/OCR.rar`（371MB）及历史遗留 `data/images/` 切片会拖慢跨机同步；
5. **远程工作站 IP 变更（`<REMOTE_IP>` 配置）及 V2 配置档传递缺陷**：现有 `scripts/remote_4060.ps1` 中 `start-train-det` 未向 `run_train_det.bat` 透传 `$Profile`（导致默认跑 V1 而非 V2 检测配置），且 `scripts/run_sequential_training.py` 仍指向 V1 配置与旧目录。

## Goals / Non-Goals

**Goals:**
- 完成 421 张标注零异常净化与词表规范化更新（`211 - 1 + 16 = 226` 字，CTC 类别数 `C = 228`）。
- 实现零精度损失的分类头按字符语义热启动迁移（Warm-Start Head Remapping）以及模型-词表自绑定、维度强校验的训练/测试双向兼容闭环。
- 基于全部 421 张多分辨率真机模板均衡合成 2,579 张增强大图（总计 **3,000 张大图** 及配套平衡识别切片），消除全部 226 个词表字符与新增功能词的长尾分布。
- 通过更新后的 `<REMOTE_IP>` 远程方案（SMB `robocopy /MT:16` + WinRM 后台任务编排）完成 V2 识别与检测模型全量训练、回传、OpenVINO IR 导出（`output/inference_v2/`）及基准集 + 新验证集评测。

**Non-Goals:**
- 不维护或重训已废弃的 V1（`output/inference/`）与 Tiny（`output/inference_tiny/`）模型分支。
- 不将 PPOCRLabel 未编辑占位符 `"待识别"` 中的非目标区域字符（`待`、`识`、`别`）加入词表。
- 不对真机采集图像引入旋转增强（严格保持 `0°` 水平正立几何特性）。

## Decisions

### 1. 新标注清洗与词表规范化（双 `%` 根因结论与 `226` 字定版）
- **双 `%` 根因分析与处置结论**：
  - **原因**：`scripts/build_dict.py` 同时从 `ascii_punctuation` 引入了半角 `%`（`U+0025`，词表第 5 行）并从 `cjk_punctuation` 引入了全角 `％`（`U+FF05`，词表第 141 行）。两者并非重复字节，而是 Unicode 半角/全角同形异码（NFKC 等价）。
  - **是否有必要保留两个**：**没有必要，应仅保留半角 `%`（`U+0025`）并移除全角 `％`（`U+FF05`）**。实证统计表明，421 张真实采集图像中半角 `%` 出现 **109 次**（`exampledata` 8 次、`OCR1` 51 次、`OCR2` 50 次），全角 `％` 出现 **0 次**；密集字符界面上百分号字形与半角 `%` 完全一致，保留两个同形类会分流 CTC Softmax 概率并造成合成样本对 `%` 的类别干扰。同时在数据校验与评测对比中增加 `t.replace("％", "%")` 归一化映射，确保未来即便外部测试集偶现全角标注也 100% 兼容。
- **16 个新增功能键汉字扩充**：
  - 在 `scripts/build_dict.py` 的 `functional_strings` 中正式补充真机出现的功能词：`["网络", "网址", "常用", "半角", "角标", "数学", "下一项", "确认", "继续", "空格"]`，精确引入 16 个新汉字：`一`（`U+4E00`）、`下`（`U+4E0B`）、`半`（`U+534A`）、`址`（`U+5740`）、`学`（`U+5B66`）、`常`（`U+5E38`）、`格`（`U+683C`）、`标`（`U+6807`）、`用`（`U+7528`）、`网`（`U+7F51`）、`络`（`U+7EDC`）、`认`（`U+8BA4`）、`角`（`U+89D2`）、`项`（`U+9879`）、`继`（`U+7EE7`）、`续`（`U+7EED`）。
  - 更新后 `configs/rec/keyboard_dict.txt` 按 Unicode 码点升序排列，共 **`226` 行**（`211 - 1 + 16 = 226`）。
- **`data/OCR2/Label.txt` 四处未编辑占位符定点修正**：
  - 经逐框原图核验：`254.png#14`（表情图标空标签 `""`）修正为 `"###"`；`323.png#41..67`（27 个字母键上方次要快捷角标 `"待识别"`）修正为 `"###"`；`305.png#35`（右上角 `"英"` 徽标 `"待识别"`，与同图其余 9 个 `"英"` 框一致）修正为 `"英"`；`402.png#25`（主目标元素 `#` 的 `"待识别"`）修正为 `"#"`。修正前自动备份 `Label.txt`。

### 2. 训练与测试全链路词表兼容架构
- **训练端：按字符语义映射的预训练分类头热启动（Warm-Start Weight Surgery）**
  - **问题**：`PP-OCRv6_keyboard_finetune_v2.yml` 采用 `MultiHead`（`CTCHead` 输出 `N+2 = 228` 类，`NRTRHead` 词表 `N+5 = 231` 类）。若直接加载旧 211 字权重 `output/rec_finetune_v2/best_accuracy`（`CTC=213, NRTR=216`），`ppocr/utils/save_load.py` 会因形状不匹配跳过整个 `CTCHead.fc` 与 `NRTRHead` 投影层。
  - **方案**：新增权重迁移构建步骤（集成于 `tools/train_rec.py` 预加载钩子或独立初始化权重生成脚本 `scripts/remap_rec_pretrained_head.py`，输出 `./weights/PP-OCRv6_rec_v2_226dict_init`）：
    1. 原样拷贝全部 `backbone.*` 与 `head.ctc_encoder.*` / Transformer 层参数；
    2. 对 `head.ctc_head.fc.weight`（`[120, C_ctc]`）与 `bias`（`[C_ctc]`）：索引 `0`（`blank`）直接继承旧索引 `0`；对新词表中的每个字符 `ch`（含末尾追加的 `' '` 空格），若存在于旧 211 字词表（210 个保留字符 + 空格），将其旧列向量/偏置精确拷贝至新列索引；仅对新增 16 个汉字列采用 Kaiming/零偏置微幅初始化；
    3. 对 `NRTRHead` 的 `word_emb.weight`（`[C_nrtr, 384]`）与 `tgt_word_prj.weight`（`[384, C_nrtr]`）：保留前序特殊符号（`<s>`, `</s>`, `<pad>` 等）与空格及 210 个存量字符的嵌入向量，仅初始化 16 个新字符。
  - **备选对比**：相比“仅在词表末尾追加字符”，按字符语义重映射既能移除中间第 141 行的冗余 `％` 并保持 `build_dict.py` 确定性排序规范，又能 100% 保留存量 210 个字符的分类边界。
- **导出与测试/推理端：模型同目录词表固化 + 通道维度自校验**
  - **导出固化（`tools/export_model.py`）**：导出 `rec` 模型至 `output/inference_v2/rec/` 时，自动将当前 `character_dict_path` 拷贝为 `output/inference_v2/rec/keyboard_dict.txt`，并自动重生成 `output/inference_v2/rec/special_symbol_mapping.json`（动态计算全量 `0..227` CTC ID 及 `PUNCT_PEAK_WHITELIST` 对应的最新 CTC ID 集合，消除第 141 行移除后 `147 -> 146` 的静态索引漂移）。导出前将旧版 211 字 `output/inference_v2/rec/` 备份至 `output/inference_v2/rec_211dict_bak/`。
  - **推理/评测维度自适配与防错（`tools/infer_openvino.py`、`scripts/evaluate_and_visualize.py`、`scripts/visualize_predictions_only.py`）**：
    1. 加载 `rec_openvino.xml` 后读取输出张量第三维 $C_{\text{model}}$（例如 `228` 或旧模型 `213`）；
    2. 当用户未显式强制指定 `--dict-path` 且默认 `configs/rec/keyboard_dict.txt` 的 `len(chars) + 1 != C_model` 时，自动检测 `<rec_model_dir>/keyboard_dict.txt` 是否匹配 $C_{\text{model}}$ 并无缝切换加载；
    3. 若最终 `len(character_list) + 1 != C_model`，立即抛出明确错误提示模型通道数与词表行数不匹配，彻底杜绝静默错位解码；
    4. 同步支持通过 `scripts/build_annotation_bundle.py` 及交付配置同步更新下游离线标注包与 C++ 参考包配置。

### 3. 421 → 3,000 张多源数据集构建与存储优化方案
- **统一数据集目录结构（`data/dataset_3000/`）**：
  - 为避免污染 `exampledata/` 下的 30 张纯基准测试目录、同时避免与 `data/images/` 旧合成缓存混淆，构建统一训练数据目录 `data/dataset_3000/`：
    - 真实图像直接引用原相对路径（以仓库根目录 `./` 为检测 `data_dir`，记录 `exampledata/1.png`、`data/OCR1/31.bmp`、`data/OCR2/227.png`），无需重复拷贝 421 张原图；
    - 合成增强大图保存于 `data/dataset_3000/synth_images/synth_0001.jpg ... synth_2579.jpg`（采用高品质 JPEG `quality=95` 存储，单图约 `180~280KB`，2,579 张仅约 `550MB`，相比 PNG 节省 `>3GB` 磁盘与远程传输体积且无损 OCR 特征）；
    - 识别裁剪切片保存于 `data/dataset_3000/crop_img/`（小图 PNG 无损保存，保障微小标点边缘清晰度）。
- **样本规模与全量参与训练策略（不留独立测试集）**：
  - **大图检测集（共 3,000 张唯一图像 100% 参与训练）**：全部 421 张真实标注图 + 2,579 张基于全部 421 张真机模板随机抽取并经 `DeficitSampler` 重绘目标元素的零旋转增强图（精确凑足 `421 + 2579 = 3000` 张，零留出）。
    - 训练集 `train_det_split.txt`：全部 421 张真实标注图（过采样权重 ×2 共 842 条以强化真机分布主导地位）+ 全部 2,579 张合成增强图（共 3,421 条，覆盖 100% 的 3,000 张唯一图像）；
    - 训练监控集 `val_det_split.txt`：仅从训练池内抽样 100 张用于训练过程中的 `best_accuracy` 指标监控，不从训练集剔除任何真实或合成图像。
  - **目标元素识别切片集**：
    - 对 421 张真实图的约 `12,300` 个有效目标元素提取紧贴框抖动切片及扁平/圆点符号（`_`, `-`, `—`, `——`, `.`, `·`）同行基线对齐切片；
    - 对 2,579 张合成图采样提取长尾补偿与新增多字符功能键（`"网络"`, `"网址"`, `"常用"`, `"半"`, `"角标"`, `"数学"`, `"下一项"`, `"确认"`, `"继续"`, `"空格"`, `"中英"`, 九宫格字母串等）切片，控制总识别切片规模在约 `80,000 ~ 110,000` 张高信息量平衡样本（确保 226 个字符每个字符样本数充足且 8GB+ GPU 单轮训练耗时控制在约 8~15 秒/epoch，40 epochs 约 8~12 分钟内高效收敛）。

### 4. 远程 `<REMOTE_IP>` 同步与顺序训练方案
- **IP 切换与连接双栈**：
  - 将 `scripts/remote_4060.ps1` 的默认 `$FallbackIP` 支持通过环境变量或参数配置（保留 `$ComputerName = "<REMOTE_HOST>"` 优先与 SMB `\\<REMOTE_IP>\<REMOTE_SHARE>` 高速直连及 WinRM 回退机制），同步更新 `TrustedHosts` 引导命令及 `scripts/run_tiny_pipeline.py` 中的旧 IP 常量。
- **高效干净同步策略（`Invoke-SyncPush`）**：
  - 在 `robocopy` 与 WinRM 同步过滤规则中新增排除大体积归档文件（`/XF *.pyc *.rar *.zip`）与旧冗余合成目录（`data\images`、`exampledata\synth_images`、`exampledata\dataset_backup_orig30`），避免无意义传输 `data/OCR.rar`（371MB）；
  - 针对 `data/dataset_3000/` 使用镜像同步（`/MIR` 仅作用于受控生成目录 `data\dataset_3000`，主工程根目录仍保持安全的 `/E /XO` 绝不触碰远端 `.venv`），保证远端 3,000 张数据集与本地 100% 一致且无残留脏切片。
- **V2 顺序后台训练与回传闭环**：
  - 修复 `scripts/remote_4060.ps1` 中 `start-train-det` 的启动命令为 `"run_train_det.bat $prof $extra"`，支持 `-Action start-train-det -Profile v2`；
  - 升级 `scripts/run_sequential_training.py` 默认使用 `-Profile v2` 顺序调度：
    1. 远端启动 PP-OCRv6 V2 识别训练（`configs/rec/PP-OCRv6_keyboard_finetune_v2.yml`，加载 226 字热启动权重，输入 `[3, 48, 160]`）；
    2. 轮询/等待完成后远端启动 DBNet V2 检测训练（`configs/det/PP-OCRv6_det_keyboard_finetune_v2.yml`，`cal_metric_during_train: true` 以保存 `best_accuracy`）；
    3. 执行 `sync-pull` 拉取 `output/rec_finetune_v2/` 与 `output/det_finetune_v2/` 权重与日志；
    4. 本地运行 `tools/export_model.py` 导出静态图与 OpenVINO IR（含同目录 226 字词表与映射 JSON）至 `output/inference_v2/`，并运行 30 张基准集 + 留出真机验证集端到端评测。

## Risks / Trade-offs

- **[风险 1] `PP-OCRv6_det_keyboard_finetune_v2.yml` 当前 `cal_metric_during_train: false` 导致不产出 `best_accuracy.pdparams`** → **缓解措施**：在 `PP-OCRv6_det_keyboard_finetune_v2.yml` 中开启 `cal_metric_during_train: true`（验证集 100 张每 200 step 评测极快），同时在导出脚本中兼容 `best_accuracy` 不存在时自动回退至 `latest` 并校验指标。
- **[风险 2] 3,000 张大图全量裁剪若不做上限控制可能产生近 10 万+ 冗余常规字母小图导致磁盘小文件膨胀与 SMB 同步变慢** → **缓解措施**：对 421 张真实图全量保留并适度抖动采样，对 2,579 张合成图仅针对被重绘的目标长尾字符、标点及多字符功能键提取识别切片（跳过高频已饱和常规字母的重复裁剪），将总切片控制在约 `60,000 ~ 90,000` 张精选样本，兼顾 SMB 秒级同步与全词表高精度收敛。
- **[风险 3] 远端机器更换 IP 为 `<REMOTE_IP>` 后本机 WinRM `TrustedHosts` 可能尚未包含新 IP** → **缓解措施**：`remote_4060.ps1` 优先走 SMB 直连传输文件，若 WinRM 触发 NTLM `TrustedHosts` 拦截，立即检查并提示（或在管理员权限可用时更新）包含 `<REMOTE_IP>` 的 `TrustedHosts` 配置。

## Migration Plan

1. **备份与数据净化**：备份现有 `configs/rec/keyboard_dict.txt`、`data/OCR2/Label.txt` 与 `output/inference_v2/`；修复 `OCR2/Label.txt` 4 处占位符，更新 `build_dict.py` 生成 226 字 `keyboard_dict.txt`，校验 421 张图像 0 OOV。
2. **兼容层与热启动权重构建**：升级 `train_rec.py` / 权重重映射脚本生成 226 字热启动初始权重，升级 `export_model.py`、`infer_openvino.py`、`evaluate_and_visualize.py`、`visualize_predictions_only.py` 实现模型同目录词表绑定与通道维度强校验（并验证旧 211 字模型在同目录词表下仍可正常推理不报错）。
3. **3,000 张增强数据集生成**：运行升级后的多源合成脚本在 `data/dataset_3000/` 下构建 421 真机 + 2,579 合成共 3,000 张检测与平衡识别数据集，更新 V2 检测/识别 YAML 数据路径。
4. **远程 `<REMOTE_IP>` 同步与训练**：更新 `remote_4060.ps1` 目标 IP 为 `<REMOTE_IP>`，探测远端连通性与 8GB+ GPU 环境，执行 `sync-push` 推送 3,000 张数据集与代码，顺序执行 V2 识别与检测训练。
5. **权重拉取、导出与兼容评测验证**：执行 `sync-pull` 拉取权重，导出新版 V2 OpenVINO IR 至 `output/inference_v2/`，在 30 张基准集及新增 `OCR1`/`OCR2` 留出验证集上运行端到端评测与可视化验证（若指标异常，可随时从备份恢复 `output/inference_v2/rec_211dict_bak/`）。
