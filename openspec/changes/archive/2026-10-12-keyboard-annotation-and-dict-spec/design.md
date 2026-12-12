## Context

The repository provides an end-to-end PP-OCRv6 migration training and OpenVINO deployment pipeline for screen UI and dense symbol layouts captured under complex lighting.
In `exampledata/`, 30 industrial camera images exhibit 5 primary keyboard layouts:
1. 26-key QWERTY (light and dark themes, with secondary small numeric/symbol superscripts above letters);
2. 9-key Pinyin keypads (compound labels such as `2 / ABC`, `分词`, and vertical candidate bars);
3. Numeric and dialer keypads (with sub-labels like `ABC`, voicemail icons, and oversized call buttons);
4. Bank/system security keypads ("安整图" with randomized layouts and shield icons);
5. Chinese and English punctuation panels (with paired brackets `《》`, `【】`, `“”`, currency marks `¥`, `€`, `£`, `$`, and category switchers `最近`, `中文`, `表情`).

The current dictionary `configs/rec/keyboard_dict.txt` contains 185 characters and misses multiple symbols, currency marks, and function characters, and lacks an icon encoding standard.

## Goals / Non-Goals

**Goals:**
- Provide a definitive annotation guideline resolving single vs. multi-target dilemmas for compound keycaps and small superscripts.
- Recommend and integrate standard annotation tools (PPOCRLabel and X-AnyLabeling) with automated dataset conversion.
- Expand `keyboard_dict.txt` from 185 to ~240+ characters to achieve 100% character coverage across all keyboard types.
- Standardize non-text functional icon handling via Unicode code point mapping and semantic tag aliasing.
- Document critical model retraining and dictionary mutation constraints to prevent CTC head shape crashes.

**Non-Goals:**
- Annotating dynamic, transient text outside keycaps (e.g. typing candidate preview sentences "干啥的工人", "喜欢 少 想 好 烦 久") as fixed keyboard keycaps. Candidate words belong to a general NLP/OCR corpus if needed, not keyboard keycaps.
- Redesigning the underlying PP-OCRv6 model architecture.

## Decisions

### Decision 1: Target Annotation Policy — Primary Glyph Center vs. Small Superscript
- **Chosen Option**: **Tight Text-Region Mode (Primary Character Centric)** as default, with **Dual-Target Split** reserved for long-press testing.
- **Rationale**:
  - In automated touch testing, the downstream system uses the bounding box geometric center.
  - If a keycap (e.g., `q` with small `1`) is annotated as `q1` in a single bounding box, CTC recognition becomes order-dependent (`q1` vs `1q`), and the predicted bounding box center remains the same button center.
  - Marking only the primary key `q` allows synthetic data generators to treat the superscript `1` as background texture/noise, making recognition invariant to whether superscripts exist.
  - If long-press verification of `1` is required, `1` must be boxed separately as its own small bounding box, but this is optional and not needed for standard key typing.
- **Alternatives Considered**:
  - *Composite annotation (labeling `q^1`)*: Breaks standard CTC character-level alignment and produces hallucinations when switching keyboards without superscripts.

### Decision 2: Annotation Tooling & Pipeline Architecture
- **Chosen Option**: **PPOCRLabel** for direct PaddleOCR polygon annotation, or **X-AnyLabeling** for modern YOLO/SAM assisted polygon annotation, coupled with `tools/prepare_dataset.py`.
- **Rationale**:
  - `PPOCRLabel` runs directly inside `.venv` and exports PaddleOCR standard label format (`Label.txt`).
  - `X-AnyLabeling` provides advanced auto-labeling via AI models if manual polygon drawing becomes too slow.
  - `tools/prepare_dataset.py` acts as the single source of truth for converting polygon boxes into `train_det.txt` and cropped patches into `train_rec.txt`.
- **Alternatives Considered**:
  - *LabelImg*: Only supports horizontal rectangular boxes (AABB), failing when keyboards have slight camera tilt or perspective skew.

### Decision 3: Non-Text Functional Icon Representation
- **Chosen Option**: **Standard Unicode Glyphs with Semantic Tag Aliasing**.
  - Internal Model Representation: Standard single Unicode code points:
    - Shift: `⇧` (U+21E7)
    - Backspace: `⌫` (U+232B)
    - Enter: `↵` (U+21B5)
    - Space: `␣` (U+2423)
    - Dropdown: `∨` (U+2228)
    - Close: `✕` (U+2715)
    - Microphone: `🎤` or mapped Unicode token
  - Annotation UI Representation: Annotators can either type the Unicode character or use bracketed tags like `<del>`, `<shift>`, `<enter>`, `<space>`, `<mic>`, `<close>`.
  - Converter (`prepare_dataset.py`) converts tags to the single Unicode character before dictionary indexing and training.
- **Rationale**:
  - CTC recognition operates at the single-character token level. Representing an icon as multiple characters (`<del>`) forces the model to learn multi-character sequences for a single icon image, creating CTC blank insertion errors.
  - A 1-to-1 visual icon $\leftrightarrow$ 1 Unicode token ensures robust convergence.

### Decision 4: Dictionary Expansion & Model Head Synchronization
- **Chosen Option**: Explicit dictionary recompilation script (`scripts/build_dict.py`) with strict format rules:
  1. Deduplication and Unicode ascending sort;
  2. LF (`\n`) line terminators only;
  3. Strict UTF-8 encoding without BOM;
  4. Automatic configuration updater to synchronize `out_channels = len(dict) + 2` (accounting for CTC blank and space) in `configs/rec/*.yml`.

## Risks / Trade-offs

- **[Risk]** Adding characters changes CTC head dimension, making existing pretrained/fine-tuned checkpoints incompatible with new config.
  $\rightarrow$ **Mitigation**: Use transfer learning script `tools/train_rec.py` with `--weights_mode transfer` (copies backbone weights, re-initializes linear classification head).
- **[Risk]** Small superscripts (e.g. `1` above `q`) might confuse CTC if not augmented.
  $\rightarrow$ **Mitigation**: In `tools/synth_keyboard_data.py`, randomly inject small secondary numbers and symbols in keycap corners during training data synthesis.
- **[Risk]** Dark mode vs. light mode contrast inversion.
  $\rightarrow$ **Mitigation**: Ensure the 30 images and synthetic generator include both dark and light keyboards (as observed in `7.png`, `13.png`, `14.png`).
