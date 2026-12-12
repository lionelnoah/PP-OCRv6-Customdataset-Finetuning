## Why

In `exampledata/`, 30 real-world target scene images encompass 26-key QWERTY keyboards, 9-key Pinyin layouts, numeric dialers, security scrambled keypads, and extensive symbol selector panels. The existing dictionary (`configs/rec/keyboard_dict.txt`) lacks critical keyboard elements:
1. Secondary small superscript characters (numbers, shift symbols above letters, sub-labels like `ABC` on dialer `2`);
2. Functional icons and non-text symbols (Backspace `⌫`, Shift `⇧`, Enter `↵`, Space `␣`, Microphone, Lock);
3. Currency symbols (`€`, `£`), bracket pairs (`〈〉`, `〔〕`, `“”`), and functional Chinese keycap text (`最近`, `中文`, `表情`, `重输`, `分词`, `换行`).

Without a clear annotation specification (defining whether small characters should be separated or ignored, what annotation tool to use, and how icons are mapped) and a robust dictionary expansion protocol, detection and recognition models cannot be trained consistently, resulting in missed keys or CTC dimension mismatches.

## What Changes

- **Annotation Specification & Tooling Strategy**: Establish a rigorous annotation standard for multi-character and compound keycaps, specifically addressing secondary small characters (sub-labels/superscripts) based on downstream center-point localization requirements vs. dual-layer recognition; recommend the standard labeling workflow using PPOCRLabel (or AnyLabeling) with standard format conversion.
- **Dictionary Gap Remediation**: Expand `keyboard_dict.txt` to cover all missing characters, bracket pairs, European currency marks (`€`, `£`), and Chinese function keys discovered across the 30 camera images.
- **Non-Text Symbol Encoding Standard**: Define the tokenization and encoding standard for functional icons (using standardized Unicode code points such as `⌫` U+232B, `⇧` U+21E7, `↵` U+21B5, `␣` U+2423, or special bracketed tags `<del>`, `<shift>`, `<enter>`, `<space>`, `<mic>`).
- **Dictionary Mutation & Model Training Constraints**: Specify the mandatory safety rules when mutating the character dictionary (model head retraining, blank index preservation, newline stripping, UTF-8 LF encoding).

## Capabilities

### Modified Capabilities
- `keyboard-recognition-training`: Update the `Keyboard Character Dictionary Management` and `Keyboard Dataset Preparation and Camera Simulation` requirements to support multi-character/superscript keycap annotation rules, icon tokenization, and strict dictionary sync validation.

## Impact

- `configs/rec/keyboard_dict.txt`: Character count increases from ~185 to ~240+, requiring recognition model head dimension updates (`out_channels: num_chars + 1` or `+ 2`).
- `scripts/build_dict.py`: Extended to include icon tokens, currency symbols, and keyboard panel characters.
- `tools/prepare_dataset.py`: Updated to validate and parse complex keycap annotations, icon mapping, and ignore-list filtering.
- Downstream click automation: Provides deterministic center coordinates whether targeting the main keycap or specific sub-characters.
