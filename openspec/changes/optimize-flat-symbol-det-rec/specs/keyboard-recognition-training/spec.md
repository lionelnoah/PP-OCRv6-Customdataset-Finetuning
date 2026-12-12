## ADDED Requirements

### Requirement: Context-Preserving Flat Symbol Crop-to-Recognition Bridge
The system SHALL preserve row-aligned vertical keycap context when cropping detected ultra-flat horizontal symbols (`_`, `-`, `—`, `——`, `…`) and small baseline-sensitive punctuation (`.` vs `·`) before feeding them into the recognition resize transform (`[3, 48, 160]`), preventing vertical baseline erasure and horizontal aspect-ratio saturation.

#### Scenario: Row-baseline aligned vertical context cropping on flat or short detection boxes
- **WHEN** a detected bounding box exhibits a high horizontal aspect ratio ($W / H \ge 1.8$) or a small vertical height ($H < 30\text{px} \cdot S$)
- **THEN** the cropping bridge aligns the vertical sampling window with the median vertical center $Y_{\text{row}}$ of peer keycaps in the same keyboard row (falling back to symmetric vertical expansion when fewer than 3 peer keys exist in the row) to a scale-adaptive context height $H_{\text{ctx}} \ge \max(H, \min(48 \cdot S, 0.75 W))$ clamped within image boundaries before perspective warping, ensuring bottom-aligned `_` and `.` remain in the lower portion of the crop while center-aligned `-`, `—`, and `·` remain vertically centered, and preventing `RecResizeImg` from over-stretching short hyphens into full-width bars.

#### Scenario: Preserving tight crops on standard upright keys
- **WHEN** a detected bounding box has a normal aspect ratio ($W / H < 1.8$) and sufficient vertical height ($H \ge 30\text{px} \cdot S$)
- **THEN** the cropping bridge applies standard perspective transformation without excess vertical expansion, avoiding adjacent row interference.

## MODIFIED Requirements

### Requirement: Keyboard Dataset Preparation and Camera Simulation
The system SHALL provide both synthetic data generation simulating target scene captures and a pipeline to format real camera annotations into DB detection and PP-OCRv6 recognition datasets adhering to standardized small character, multi-character keycaps, ultra-flat horizontal symbols (`_`, `-`, `—`, `——`, `…`), and icon handling rules, supporting both physical button keycaps and borderless candidate/symbol panels. The synthetic dataset generation SHALL support multi-weight font rendering (Regular, Bold, Heavy), bounded center jittering ($\pm 3\text{px}$) for punctuation, distinct vertical baseline and horizontal span modeling for ultra-flat horizontal symbols, and balanced generation for multi-character keyboard sequences.

#### Scenario: Synthetic keyboard keycap generation
- **WHEN** the data synthesis script (`scripts/synthesize_keyboard_dataset.py`) is executed
- **THEN** the system outputs keycap image patches containing simulated screen moiré, perspective distortion, glare, blur, and dual-layer compound characters, renders thin punctuation with randomized multi-weight fonts (Regular, Bold, Heavy) and spatial center jittering ($\pm 3\text{px}$), and writes corresponding line annotations in `train_rec.txt`.

#### Scenario: Distinct geometric synthesis for ultra-flat horizontal symbols
- **WHEN** the synthesis engine renders ultra-flat horizontal symbols (`_`, `-`, `—`, `——`) onto a keycap region
- **THEN** it enforces distinct vertical baselines (`_` shifted downward by $0.24 \sim 0.30 H_{\text{box}}$ toward the keycap bottom; `-`, `—`, and `——` centered vertically at $cy$) and non-overlapping horizontal span ratios (`-` within $0.24 \sim 0.35 W_{\text{box}}$ without heavy stroke thickening, `_` within $0.45 \sim 0.60 W_{\text{box}}$, `—` within $0.68 \sim 0.82 W_{\text{box}}$, and `——` within $0.84 \sim 0.94 W_{\text{box}}$), centers the synthesized detection bounding polygon around the rendered glyph's vertical center with sufficient vertical context height ($\ge 30\text{px}$), and crops recognition patches using row-aligned vertical keycap windows so `_` always resides in the bottom half of its recognition training patch.

#### Scenario: Multi-character keyboard key synthesis
- **WHEN** synthesizing 9-key multi-character sequences (such as "ABC", "PQRS", "MNO", "TUV", "GHI", "WXYZ")
- **THEN** the synthesis engine produces wide crops formatted for wider temporal sequence models without horizontal clipping or character omission.

#### Scenario: Real camera annotation conversion
- **WHEN** exported PPOCRLabel or AnyLabeling annotation files are processed by the dataset formatter
- **THEN** the system normalizes paths, crops text regions according to 4-point bounding polygons (applying row-baseline aligned vertical context windows for tight `_`, `-`, `—`, and `.` annotations so bottom-aligned symbols are never vertically centered in recognition training crops), produces polygon labels for DB detection (`train_det.txt`), crops single keycaps for recognition (`train_rec.txt`), resolves icon tokens, filters ignored regions, and splits training and validation sets.

#### Scenario: Borderless candidate and symbol panel annotation conversion
- **WHEN** real camera annotations containing borderless symbol panels or candidate word bars are processed
- **THEN** the system extracts tight character bounding polygons without requiring artificial button boundaries, excludes omitted secondary sub-characters, and crops individual symbol patches for recognition training.

### Requirement: DB Text Detection Tuning and Fine-Tuning
The system SHALL support configuring, post-processing tuning, and fine-tuning the V2 DB text detection model (`output/inference_v2/det`) specifically for isolated keycaps, borderless symbol panels, small isolated punctuation marks, and ultra-flat horizontal symbols (`_`, `-`, `—`, `——`, `…`), maintaining tight bounding polygon alignment with ground truth annotations, preventing vertical polygon collapse during training or insufficient vertical expansion during inference, performing scale-invariant and topology-adaptive post-processing across arbitrary keyboard crop sizes, suppressing non-target top toolbar icons, and accurately rendering low-baseline glyphs in visualization tags.

#### Scenario: Tuning DB post-processing parameters for keycaps
- **WHEN** evaluating detection on full keyboard images
- **THEN** the system configures `min_size: 3`, `box_thresh: 0.45` ~ `0.50`, and tunes `unclip_ratio` to `1.10` ~ `1.15` to match tight character bounding boxes, achieving a detection match rate $\ge 90\%$ on valid keyboard ground truth targets.

#### Scenario: Protecting ultra-flat horizontal symbols during DB shrink-map generation and post-processing
- **WHEN** generating DB training shrink maps or extracting bounding boxes for ultra-flat horizontal symbols (`_`, `-`, `—`, `——`, `…`) where $W / H \ge 1.8$ or short side $H < 22\text{px}$
- **THEN** the shrink-map generator enforces a raised shrink ratio floor ($\ge 0.78$) and minimum vertical core thickness ($\ge 4\text{px}$) so flat polygons never erode into empty masks, and post-processing applies aspect-aware vertical unclip compensation and keycap box geometry normalization so that 100% of standard keyboard `-`, `_`, `—`, `——`, and `…` targets are recalled with $\text{IoU} \ge 0.65$.

#### Scenario: Scale-invariant and topology-adaptive keycap post-processing across arbitrary keyboard crop resolutions
- **WHEN** executing `merge_split_zhongying_boxes`, `normalize_keycap_boxes`, and `filter_keycap_superscripts_and_noise` on keyboard images of arbitrary resolution, aspect ratio, or horizontal cropping offset
- **THEN** the post-processing pipeline dynamically computes the active keyboard bounding span $(X_{\min}, X_{\max}, Y_{\min}, Y_{\max}, W_{\text{kb}}, H_{\text{kb}})$, normalized horizontal coordinates $u(x) = (x - X_{\min}) / W_{\text{kb}}$, and median single-key unit dimensions $(W_{\text{key}}, H_{\text{key}})$ with scale factor $S = \text{clip}(H_{\text{key}} / 44.0, 0.35, 3.0)$, replacing all hardcoded `1127×1127` pixel thresholds for Zhongying split merging, bottom-row spacebar fragment merging and neighbor anchoring, keycap box resizing, bottom-row spacebar microphone suppression, and superscript/T9 sub-label filtering.

#### Scenario: Suppressing non-target top toolbar icons above the first full keyboard row
- **WHEN** running detection and topological post-filtering on cropped or full keyboard images containing a sparse top toolbar row located above the first full keyboard row ($y < Y_{\text{row1}} - 0.75 H_{\text{row1}}$)
- **THEN** the topological filter suppresses non-target toolbar icons on the left and center ($u(cx) < 0.85$, such as menu grids, emoji faces, or cursor icons) while preserving the top-right keyboard collapse/close button (`∨` or `✕` at $u(cx) \ge 0.85$).

#### Scenario: Vertically centered glyph rendering in visual prediction tags
- **WHEN** rendering predicted text labels (especially low-baseline symbols such as `_` and `␣`) inside visualization tag pills
- **THEN** the renderer compensates for the font glyph's top bounding-box offset (`bbox[1]`) and vertically centers the glyph ink within the tag pill height so no character is clipped below the tag border.

#### Scenario: Tuning DB detection for small punctuation on borderless panels
- **WHEN** evaluating detection on borderless symbol selector pages containing tiny punctuation (，, 。, 、, ·, ', )
- **THEN** the system configures DB post-processing thresholds (min_size reduced to 3-5 pixels, box_thresh adjusted between 0.45 and 0.50) so that small isolated punctuation marks are successfully retained without false filtering or merging adjacent symbols.

#### Scenario: Fine-tuning DB detection model
- **WHEN** detection fine-tuning is triggered on annotated keyboard image datasets
- **THEN** the system trains the V2 DB detector to adapt to complex screen backgrounds and exports updated OpenVINO IR weights exclusively to `output/inference_v2/det`.

### Requirement: CTC Non-Blank Peak Recovery Decoding
The system SHALL provide a standardized CTC Non-Blank Peak Recovery post-processing mechanism across all evaluation, visualization, and production inference scripts for the V2 recognition model (`output/inference_v2/rec`) to eliminate blank collapse on small isolated characters, punctuation, and ultra-flat horizontal symbols (`_`, `-`, `—`, `——`, `…`), combined with row-relative vertical baseline offset ($\Delta y_{\text{row}}$) and horizontal ink span verification.

#### Scenario: Recovering empty blank CTC predictions on single-character keys
- **WHEN** standard CTC greedy decoding (`argmax` over time steps) produces an empty string for an isolated keycap crop
- **THEN** the decoder searches the temporal sequence matrix across non-blank class indices (\(c > 0\)), finds the maximum activation $\hat{c} = \arg\max_{c > 0} \max_t P(c, t)$, and outputs the corresponding character token if the peak probability exceeds the activation threshold and matches the punctuation peak whitelist, restoring valid punctuation and flat symbol recognition.

#### Scenario: Disambiguating ultra-flat horizontal symbols and baseline-sensitive punctuation using row-relative geometric priors
- **WHEN** decoding a flat horizontal symbol crop whose predicted label is in `{"-", "_", "—", "——"}` or a dot punctuation crop in `{".", "·"}`
- **THEN** the post-decoder calibrates predictions using the detected stroke's vertical center offset relative to the peer keyboard row centerline ($\Delta y_{\text{row}} = cy_{\text{ink}} - Y_{\text{row}}$, distinguishing bottom-baseline `_` and `.` where $\Delta y_{\text{row}} \ge +0.16 H_{\text{row}}$ from center-aligned `-`, `—`, `——`, and `·` where $|\Delta y_{\text{row}}| \le 0.12 H_{\text{row}}$) together with the crop's internal vertical ink center and horizontal ink span ratio (distinguishing short `-` from wide `—` / `——`).

#### Scenario: Preserving standard sequence decoding on multi-character keys
- **WHEN** standard CTC greedy decoding produces a non-empty sequence containing one or more characters
- **THEN** the decoder preserves the greedy collapsed sequence unchanged, ensuring multi-character words and combinations are not altered by the single-character fallback.
