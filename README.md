# PaddleOCR (PP-OCRv6) 自定义数据集迁移训练与 OpenVINO 生产部署方案

本项目面向垂类自定义数据集 OCR 场景（如屏幕界面字符、密集单字符/小目标识别、工业仪表与铭牌、自定义符号集及端到端目标中心坐标定位等），提供全套 **PP-OCRv6** 迁移训练、数据集构建、离线便携打包及 **OpenVINO** 端到端生产部署方案。

---

## 目录
- [一、核心架构与技术选型](#一核心架构与技术选型)
- [二、目录结构规范](#二目录结构规范)
- [三、环境搭建与验证](#三环境搭建与验证)
- [四、一键离线打包、跨机迁移与远程 GPU 管控](#四一键离线打包跨机迁移与远程-gpu-管控)
- [五、自定义字符字典管理](#五自定义字符字典管理)
- [六、混合数据集制作流水线](#六混合数据集制作流水线)
- [七、PP-OCRv6 识别模型迁移训练](#七pp-ocrv6-识别模型迁移训练)
- [八、DB 文本检测的垂类调优与微调](#八db-文本检测的垂类调优与微调)
- [九、精度评估与 Bad Case 追踪](#九精度评估与-bad-case-追踪)
- [十、OpenVINO 生产部署与模型导出](#十openvino-生产部署与模型导出)

---

## 一、核心架构与技术选型

### 1. 模型架构：PP-OCRv6
- **骨干网络**：基于统一的 **PPLCNetV4** 与 MetaFormer 架构，分为 Tiny（1.5M）、Small（7.7M，推荐默认）与 Medium（34.5M）三级；
- **精度提升**：相比上一代 v4/v5，v6 在显示屏字符、点阵字、单字符与复杂背景上的识别准确率显著提升，且 CPU 推理速度大幅加快。

### 2. OCR 三大模块在垂类自定义场景中的工程定位

| 模块 | 原理/演进版本 | 在本方案中的实施策略 | 垂类/自定义场景关键考量 |
| :--- | :--- | :--- | :--- |
| **文本识别 (REC)** | **PP-OCRv6_rec**（PPLCNetV4 + MetaFormer + CTC） | **必须迁移微调（方案第一核心）** | 将 6623 字通用头替换为精简的垂类专用字典（内置示例字典约 200 余类字符）；注入反光、摩尔纹与字体仿真，显著减少单字符、密集小目标与标点误识。 |
| **文本检测 (DB)** | **DBNet / DB++**（可配置 PP-OCRv6_det） | **专属调优 + 可选微调（方案第二核心）** | 默认通用 DB 易漏检微小标点或将相邻密集区域连框。方案提供：（1）密集小目标后处理参数调优（降低 `box_thresh`，放宽 `min_size`、调小 `unclip_ratio`）；（2）基于整图多边形标注的微调脚本。若下游已有固定网格切图，亦可直通 REC。 |
| **方向分类 (CLS)** | **PPLCNet_cls**（0°/180° 二分类） | **默认 Bypass（按需开启）** | **正立固定机位严禁无条件开启 CLS**，否则 `'O'`, `'0'`, `'+'`, `'-'`, `'X'`, `'I'`, `'8'` 等对称字符会发生高频误翻转；方案默认关闭 CLS 直通识别，降低约 30% 时延并避免误翻转，同时保留多方向场景可选项。 |

### 3. OpenVINO 生产端到端闭环
```text
待识别整图输入
      │
      ▼
OpenVINO DB 检测 (det_openvino.xml/bin) ——> 自动分割出各个独立目标区域的多边形框
      │
      ▼
目标区域几何仿射切片 (Bypass CLS，直通识别)
      │
      ▼
OpenVINO PP-OCRv6 识别 (rec_openvino.xml/bin) ——> 基于自定义字典输出文本与置信度
      │
      ▼
最终输出：[{ "text": "A", "confidence": 0.99, "center": (320, 856), "box": [...] }, ...]
      │
      ▼
直接输出识别文本与目标中心坐标 (320, 856)，供下游自动化系统或业务流程调用！
```

---

## 二、目录结构规范

```text
PADDLEOCRTRAIN/
├── .venv/                      # 工程专用 Python 3.10 虚拟环境（由脚本自动生成）
├── configs/                    # 模型配置文件
│   ├── rec/
│   │   ├── keyboard_dict.txt   # 垂类精简自定义字符字典示例（可扩展修改）
│   │   ├── PP-OCRv6_keyboard_5g.yml # 低显存（~5GB）训练配置示例
│   │   └── PP-OCRv6_keyboard_8g.yml # 主流 8GB 显存加速训练配置示例
│   └── det/
│       └── PP-OCRv6_det_keyboard.yml # 密集小目标 DB 检测配置示例
├── data/                       # 数据集目录（不纳入版本控制）
│   ├── raw/                    # 原始采集图像与 PPOCRLabel 原始标注
│   ├── images/                 # 处理后的切片与整图
│   └── processed/              # 训练/验证文本列表 (train_rec.txt, val_rec.txt 等)
├── output/                     # 训练权重与产出物（不纳入版本控制）
│   ├── bad_cases/              # 评估排查导出的误识别图片与 JSON 报告
│   └── inference/              # 导出的 Paddle 静态模型与 OpenVINO IR 模型
├── packages/                   # 离线部署依赖包缓存 (*.whl)
├── scripts/                    # 环境与自动化工具脚本
│   ├── setup_env.bat           # 一键初始化虚拟环境（支持跨盘符自愈与 --recreate）
│   ├── verify_env.py           # 硬件、虚拟环境归属与运行时环境校验
│   ├── bundle_env.bat          # 一键离线打包依赖 Wheels
│   ├── install_offline.bat     # 离线机器一键还原环境（支持跨盘符自愈与 --recreate）
│   ├── remote_4060.ps1         # WinRM / CIM 远程 GPU 工作站全流程管控脚本
│   └── build_dict.py           # 字符字典构建工具
├── tools/                      # 核心训练、数据与推理流水线工具
│   ├── synth_keyboard_data.py  # 屏幕光学缺陷（摩尔纹/反光/模糊）合成数据生成器示例
│   ├── prepare_dataset.py      # PPOCRLabel 转换与字符校验
│   ├── download_pretrained.py  # 官方最新预训练权重自动下载
│   ├── train_rec.py            # PP-OCRv6 识别迁移微调脚本
│   ├── train_det.py            # DB 检测微调脚本
│   ├── evaluate.py             # 综合精度评估与 Bad Case 导出
│   ├── export_model.py         # 动转静与 OpenVINO IR 自动编译
│   └── infer_openvino.py       # 生产端 OpenVINO 闭环推理（输出文本与中心坐标）
├── run_train_rec.bat           # 一键启动识别训练快捷批处理
├── run_train_det.bat           # 一键启动检测训练快捷批处理
└── requirements.txt            # 项目依赖锁定清单
```

---

## 三、环境搭建与验证

本项目通过项目根目录下的 `.venv` 实现完全隔离，不污染系统环境。

### 1. 一键初始化环境（联网机器）
在工程根目录下双击或在命令行运行：
```cmd
scripts\setup_env.bat
```
该脚本会自动：
1. 查找系统中的 Python 3.10；
2. 在当前目录下创建 `.venv`；
3. 使用国内高速镜像安装 `paddlepaddle-gpu==2.6.2`、`paddleocr` 以及 `openvino>=2024.0.0`；
4. 自动调用 `scripts\verify_env.py` 校验 GPU 与 OpenVINO。

### 2. 手动执行环境校验
```cmd
.venv\Scripts\activate
python scripts\verify_env.py
```
若全部通过，终端将显示：
```text
[PASS] Python 3.10 detected.
[PASS] PaddlePaddle-GPU CUDA acceleration is working properly!
[PASS] OpenVINO runtime initialized successfully.
>>> ALL CHECKS PASSED! The environment is ready for training and deployment. <<<
```

---

## 四、一键离线打包、跨机迁移与远程 GPU 管控

为了方便将整个训练环境和脚本迁移到其他无网机器、边缘设备或**远程 8GB 显存 GPU 训练主机（如 `<REMOTE_HOST>` / `<REMOTE_IP>`）**上运行与集中管理：

### 方式 A：离线打包与手动整包拷贝部署（自动修复跨盘符 `.venv`）

> **注意**：Python `.venv` 内部硬编码了源机器的盘符与路径（如 `X:\path\to\PADDLEOCRTRAIN\.venv`）。当将工程文件夹拷贝到新机器的不同路径（如 `D:\path\to\PADDLEOCRTRAIN`）时，`setup_env.bat` 和 `install_offline.bat` 会**自动检测路径不匹配的残留 `.venv` 并清理重建**，也可显式传入 `--recreate` 强制重建。

1. **在源机器上打包离线 Wheel 缓存（若目标机无外网）**：
   ```cmd
   scripts\bundle_env.bat
   ```
   脚本会将所有依赖（包含 PaddlePaddle-GPU、OpenVINO 等全套 `.whl`）下载缓存至 `packages\` 目录。
2. **整包拷贝**：
   将 `PADDLEOCRTRAIN` 文件夹拷贝到目标机器（如 `D:\path\to\PADDLEOCRTRAIN`）。
3. **目标机器一键恢复/重建 `.venv`**：
   - 若目标机器已缓存 `packages\*.whl`（脱网安装）：
     ```cmd
     scripts\install_offline.bat --recreate
     ```
   - 若目标机器可联网（高速镜像安装）：
     ```cmd
     scripts\setup_env.bat --recreate
     ```

### 方式 B：基于 WinRM / CIM 的远程 GPU 工作站全生命周期管控

针对已开启 Windows 远程管理（WinRM / CIM-DCOM / SMB）的远程 GPU 训练主机（例如主机名 `<REMOTE_HOST>`、IP `<REMOTE_IP>`、工作目录 `D:\path\to\PADDLEOCRTRAIN`），可通过 `-ComputerName`、`-FallbackIP`、`-RemotePath` 参数或环境变量统一使用 `scripts\remote_4060.ps1` 管理：

```powershell
# 1. 探测远端连通性、Python 3.10 与 GPU 状态
.\scripts\remote_4060.ps1 -Action ping -ComputerName "<REMOTE_HOST>" -FallbackIP "<REMOTE_IP>"

# 2. 将本机最新脚本、配置、数据集增量推送到远端（严格排除 .venv，防止覆盖远端虚拟环境）
.\scripts\remote_4060.ps1 -Action sync-push -ComputerName "<REMOTE_HOST>" -FallbackIP "<REMOTE_IP>"

# 3. 远端环境自愈初始化（自动清理拷贝过去的失效 .venv 并在远端路径重建验证）
.\scripts\remote_4060.ps1 -Action init-env -ComputerName "<REMOTE_HOST>" -FallbackIP "<REMOTE_IP>"
.\scripts\remote_4060.ps1 -Action verify -ComputerName "<REMOTE_HOST>" -FallbackIP "<REMOTE_IP>"

# 4. 在远端后台脱机启动 8GB 显存规格识别微调（脱离终端会话，断开后仍持续运行）
.\scripts\remote_4060.ps1 -Action start-train-rec -Profile 8g -ComputerName "<REMOTE_HOST>" -FallbackIP "<REMOTE_IP>"

# 5. 在远端后台脱机启动 DB 文本检测微调
.\scripts\remote_4060.ps1 -Action start-train-det -ComputerName "<REMOTE_HOST>" -FallbackIP "<REMOTE_IP>"

# 6. 实时查看远端 GPU 显存/利用率及训练日志尾部
.\scripts\remote_4060.ps1 -Action status -ComputerName "<REMOTE_HOST>" -FallbackIP "<REMOTE_IP>"
.\scripts\remote_4060.ps1 -Action logs -TailLines 80 -ComputerName "<REMOTE_HOST>" -FallbackIP "<REMOTE_IP>"

# 7. 停止远端正在运行的训练任务并释放显存
.\scripts\remote_4060.ps1 -Action stop-train -ComputerName "<REMOTE_HOST>" -FallbackIP "<REMOTE_IP>"

# 8. 将远端训练产出的模型权重、评估报告与 OpenVINO IR 模型增量拉回本机 output\
.\scripts\remote_4060.ps1 -Action sync-pull -ComputerName "<REMOTE_HOST>" -FallbackIP "<REMOTE_IP>"
```
> **脱离域控 / IP 直连提示**：若当前网络无法连接域控导致 Kerberos 报 `0x80090311`，可追加 `-UseIP -FallbackIP "<REMOTE_IP>" -Credential (Get-Credential)` 走 IP 认证连接。

---

## 五、自定义字符字典管理

通用 OCR 字典包含 6600 多个生僻字，在垂类单字符或固定词汇场景下容易引发严重误识。本方案提供精简专用字典示例（`configs/rec/keyboard_dict.txt`，约 200 余类字符），可根据实际业务自定义裁剪：
- 英文字母：`A-Z`, `a-z`
- 数字：`0-9`
- ASCII 标点及全角符号：`~!@#$%^&*()_+-=[]{}|;':",./<>?`、`、，。！？：“”‘’《》…￥`
- 常见高频功能词与控制图标字符（按业务自由增删）

重新生成或同步新字符：
```cmd
python scripts\build_dict.py
```
默认字典输出位置：`configs/rec/keyboard_dict.txt`。

---

## 六、混合数据集制作流水线

针对屏幕拍摄或复杂光照下的垂直视觉场景，方案支持合成数据与真实标注数据混合训练：

### 1. 屏幕光学缺陷数据合成示例（快速生成扩增样本）
运行仿真合成脚本：
```cmd
python tools\synth_keyboard_data.py --num 100
```
- **仿真特性**：自动注入屏幕摩尔纹（高频网格正弦干涉）、局部反光眩光（高斯高光图层）、离焦模糊、传感器噪点以及亮/暗色多主题背景；
- **产出文件**：
  - 识别标注切片：`data/processed/train_rec.txt` 与 `val_rec.txt`
  - 检测整图标注：`data/processed/train_det.txt` 与 `val_det.txt`

### 2. 真实采集图片标注（PPOCRLabel）
1. 使用官方 `PPOCRLabel` 对业务场景拍摄的整幅图像进行标注，导出得到 `data/raw/Label.txt`；
2. 运行自动切片与转换工具：
   ```cmd
   python tools\prepare_dataset.py --convert_ppocr --ppocr_file data/raw/Label.txt --raw_dir data/raw
   ```
   工具会自动将标注区域按多边形切出，并生成 `data/processed/real_rec.txt` 与 `real_det.txt`。
3. 校验是否有字典未覆盖的字符：
   ```cmd
   python tools\prepare_dataset.py --validate --label_file data/processed/train_rec.txt
   ```

---

## 七、PP-OCRv6 识别模型迁移训练

### 1. 下载预训练底座权重
```cmd
python tools\download_pretrained.py rec_ppocrv6_small
```

### 2. 启动微调训练

- **场景 A：低显存 GPU（~5GB 显存）微调**
  ```cmd
  run_train_rec.bat 5g
  ```
  采用 Small profile，将显存消耗控制在 ~3.2GB 左右。

- **场景 B：主流 8GB+ 显存 GPU 高通量加速训练**
  ```cmd
  run_train_rec.bat 8g
  ```
  采用更大 Batch Size，实现更高吞吐与更快收敛速度。

- **断点续训**：
  ```cmd
  python tools\train_rec.py -c configs\rec\PP-OCRv6_keyboard_5g.yml --resume output\rec_ppocrv6_5g\latest
  ```

---

## 八、DB 文本检测的垂类调优与微调

在密集小目标场景下，通用 DB 检测参数容易导致**微小标点漏检**与**相邻目标框粘连**。

### 1. 垂类后处理参数调优（免训练即可改善）
在 `configs/det/PP-OCRv6_det_keyboard.yml` 中已对后处理参数进行示例性优化：
- `unclip_ratio: 1.15`（默认 1.5~2.0 易使相邻密集目标膨胀粘连，调小可保持目标框独立）；
- `min_size: 3`（默认 5~10 易将小圆点 `.`、逗号 `,`、单引号 `'` 等当成噪声过滤，设为 3 可提升小目标召回）；
- `thresh: 0.3` / `box_thresh: 0.5`（提升低对比度弱边缘目标的检出率）。

### 2. DB 检测微调（可选，提升复杂背景下的边框稳定性）
```cmd
run_train_det.bat
```

---

## 九、精度评估与 Bad Case 追踪

训练过程中或导出前，运行评估工具量化指标并导出错误样本：
```cmd
python tools\evaluate.py --val_file data/processed/val_rec.txt
```
- **输出指标**：Top-1 精确匹配准确率（Exact Match Accuracy）、归一化编辑距离（NED）；
- **Bad Case 自动归档**：所有识别错误的切片图像会自动保存到 `output/bad_cases/` 目录，并生成包含置信度与排查建议的 `bad_cases_report.json`。

---

## 十、OpenVINO 生产部署与模型导出

### 1. 一键导出至 OpenVINO IR (`.xml` + `.bin`)
```cmd
python tools\export_model.py --type all
```
该命令会自动：
1. 将 Paddle 动态图权重导出为静态推理图（`inference.pdmodel`）；
2. 自动调用 OpenVINO Model Converter (`ovc`)，编译生成：
   - 识别模型：`output/inference/rec/rec_openvino.xml` & `.bin`
   - 检测模型：`output/inference/det/det_openvino.xml` & `.bin`

### 2. 生产端到端推理测试（输入原图，输出文本与中心坐标）
```cmd
python tools\infer_openvino.py --image data/test_image.jpg --device CPU
```
输出结果包含每个检测目标的文本、置信度、中心点坐标及四点框坐标：
```json
[
  {
    "text": "A",
    "confidence": 0.992,
    "center": [320, 856],
    "box": [[290, 830], [350, 830], [350, 882], [290, 882]]
  },
  {
    "text": "确定",
    "confidence": 0.988,
    "center": [720, 910],
    "box": [[660, 880], [780, 880], [780, 940], [660, 940]]
  }
]
```
并在 `output/infer_result.jpg` 上可视化标出每个目标的识别标签与中心坐标点。

### 3. C++ 生产集成指南
下游业务系统若采用 C++ 开发，可直接通过 OpenVINO C++ API 加载：
```cpp
#include <openvino/openvino.hpp>

ov::Core core;
auto model = core.read_model("output/inference/rec/rec_openvino.xml");
auto compiled_model = core.compile_model(model, "CPU");
ov::InferRequest infer_request = compiled_model.create_infer_request();

// 绑定采集到的目标区域切片数据并执行推理
// (详见 tools/infer_openvino.py 中的前处理及 CTC 解码逻辑)
```
单切片在主流 CPU 上推理仅需数毫秒，整图检测+识别总时延可控在 25ms 左右，满足高频实时闭环推理需求。
