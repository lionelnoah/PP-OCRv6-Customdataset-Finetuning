## Context

See proposal.md for background and motivation.
Currently, docs/annotation_guide.md mandates the "Single Cohesive Physical Key Principle" (贴合物理键帽原则) designed for standard 26-key QWERTY and dialer layouts where distinct key borders exist.
However, in dense symbol panels, Chinese punctuation selector panels, and candidate word bars, glyphs are tiled across a continuous, borderless background with no physical separators or key outlines. Annotators need clear architectural guidance on whether tight text-only bounding boxes are valid and whether secondary characters (such as index numbers 1~5 or corner hotkeys) can be omitted.

## Goals / Non-Goals

**Goals:**
- Formally establish that tight text bounding boxes (with slight visual padding) are the standard, valid, and recommended approach for borderless candidate and symbol panels.
- Validate that the geometric center of tight text bounding boxes accurately serves downstream automated target center-point localization.
- Reaffirm and standardize that secondary small characters (index numbers, superscript shortcuts) must NOT be annotated or concatenated into labels on borderless panels.
- Define DBNet post-processing tuning parameters (min_size, box_thresh, unclip_ratio) to reliably detect tiny isolated punctuation marks (，, 。, 、, ·, ', ") without false noise filtering.
- Update docs/annotation_guide.md with operational guidance and illustrations for borderless panels.

**Non-Goals:**
- Annotating dynamic, transient user-typed sentence previews (e.g. "干啥的工人") as fixed keycaps.
- Modifying the underlying PP-OCRv6 backbone or introducing multi-branch attention heads.

## Decisions

### Decision 1: Tight Text Bounding vs. Virtual Grid Keycap Estimation
- **Chosen Option**: **Tight Glyph Bounding (紧贴文字/符号区域框选，四周留 2~4px 边距)**.
- **Rationale**:
  1. **DBNet Edge Gradient Detection**: DBNet relies on image gradients (contrast between text strokes and background). In borderless panels, virtual keycap boundaries have zero physical visual contrast. Attempting to force DBNet to detect "imagined" boxes leads to severe boundary hallucinations, box merging, or non-convergence. In contrast, tight glyph boundaries provide crisp, reliable gradients.
  2. **Centroid Invariance for Coordinate Localization**: In borderless candidate and symbol layouts, the visual geometric center of the character glyph coincides with the target geometric center. Downstream coordinate localization directly uses the polygon bounding box center, which yields high-precision coordinate alignment.
  3. **PP-OCRv6 Recognition Quality**: Tight bounding boxes maximize character stroke fill ratio and eliminate excess monochrome background, boosting recognition confidence and preventing CTC blank collapse.
- **Alternatives Considered**:
  - *Uniform Virtual Grid Partitioning*: Annotators guess grid lines dividing the screen into cells. Rejected because different annotators produce inconsistent cell boundaries, and DBNet cannot learn boundaries where no visual contrast exists.

### Decision 2: Omission of Small Secondary Characters and Candidate Index Numbers
- **Chosen Option**: **Completely Omit Secondary Characters (严禁标注小字/副字符，严禁在标签中拼接)**.
- **Rationale**:
  1. **CTC Spatial Alignment Redline**: In a 1D CTC sequence model, concatenating a candidate word with its index number (e.g., "喜欢1" or "，1") forces the model to synthesize 2D spatial arrangements into arbitrary 1D order, creating hallucinations when deployed on keyboards without index numbers.
  2. **Natural Spatial Isolation**: By tightly bounding only the main character/symbol glyph, secondary characters (located in corners or underneath) naturally remain outside the bounding polygon, automatically becoming background.
  3. **Robustness via Synthetic Augmentation**: The synthesizer (tools/synth_keyboard_data.py) already treats corner superscripts and index labels as background texture noise, ensuring recognition invariance.
- **Alternatives Considered**:
  - *Dual-target annotation (separate box for candidate index number)*: Unnecessary labor; downstream touch automation selects candidate words by tapping the word itself, not the tiny index number.

### Decision 3: DBNet Post-processing Optimization for Small Punctuation
- **Chosen Option**: Configure adaptive post-processing thresholds in DB detection configuration:
  - `min_size`: Set to `3~5` pixels (default is often 10~15 pixels in generic OCR), ensuring single dots (。, ·) and commas (，, 、) are not discarded as noise.
  - `box_thresh`: Configure to `0.50 ~ 0.55` for high recall of low-contrast punctuation marks under industrial glare.
  - `unclip_ratio`: Maintain at `1.5 ~ 1.8` to provide adequate context padding around small glyphs without merging adjacent characters.
- **Rationale**: Industrial camera captures of high-DPI screens can render small punctuation with subtle stroke widths; tuning post-processing guarantees 100% detection recall without retraining the entire detection backbone.

### Decision 4: Handling Paired and Multi-Character Symbols
- **Chosen Option**:
  - Paired symbols printed as a single unit on the panel (e.g., “”, 《》, 【】, （）): Draw a single bounding box enclosing both marks and label with the pair string.
  - Single standalone symbols (e.g., “, ”, 《, 》): Draw individual tight boxes for each.

## Risks / Trade-offs

- **[Risk]** Tiny punctuation marks (·, 、, 。) may have small pixel areas susceptible to camera noise or glare reflections.
  -> **Mitigation**: Ensure annotators maintain a minimum 2~4 pixel margin around tiny glyphs; tune DBNet min_size to 3; augment synthetic training with localized glare on small symbols.
- **[Risk]** Dense symbol grids where adjacent symbols are closely spaced.
  -> **Mitigation**: Tight glyph bounding prevents overlap; if symbols are very close, maintain unclip_ratio <= 1.6 to prevent adjacent polygon merging.