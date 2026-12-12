## Why

In dense UI and symbol panel layouts, candidate word bars and symbol selection panels often tile punctuation marks (，, 。, ！, ？, 、, …) and candidate words across a seamless, borderless canvas without physical keycap outlines or visual separators. Annotators frequently encounter two critical dilemmas:
1. Attempting to imagine or construct virtual key boundaries introduces severe subjective variance and lacks visual edge features for DBNet detection models, causing box fusion or false boundaries.
2. Inquiring whether tight text-level bounding boxes are feasible, and whether secondary characters (such as small numeric shortcuts, candidate index numbers, or superscripts) can be omitted.

Clarifying that **tight text-region bounding boxes are valid, recommended, and standard** for borderless layouts, and formalizing that **secondary small characters must NOT be annotated or concatenated**, resolves these ambiguities, aligns with downstream center-point localization, and ensures stable PP-OCRv6 CTC model convergence.

## What Changes

- **Borderless Symbol & Candidate Panel Annotation Standard**: Formally define the annotation policy for symbol selector and candidate pages without visual key borders:
  - Tight text-bounding boxes with uniform padding (around the visual glyph) are the standard;
  - Geometric centers of tight bounding boxes directly serve as the reference coordinates for downstream automation;
  - Secondary small characters (index numbers, superscript shortcuts, auxiliary hints) SHALL NOT be annotated and SHALL NOT be concatenated into text labels.
- **DBNet Small Punctuation Detection Parameter Optimization**: Specify post-processing tuning guidelines (ox_thresh, min_size, unclip_ratio) for DB text detection to prevent small punctuation (commas, periods, single quotes) from being filtered out as noise.
- **Annotation Guidelines & Workflow Update**: Update docs/annotation_guide.md with explicit dos/don'ts, visual rules, and quick-reference examples for borderless punctuation and candidate screens.

## Capabilities

### Modified Capabilities
- keyboard-recognition-training: Extend Keyboard Dataset Preparation and Camera Simulation, DB Text Detection Tuning and Fine-Tuning, and Multi-Character and Superscript Keycap Annotation Strategy to explicitly support borderless candidate and symbol panels with tight text bounding boxes and exclusion of secondary characters.

## Impact

- docs/annotation_guide.md: Updated with dedicated section on borderless candidate and symbol selection page annotation.
- configs/det/ch_PP-OCRv4_det_student.yml and configs/det/*.yml: DB post-processing thresholds tuned to accommodate small isolated punctuation.
- 	ools/prepare_dataset.py: Validation logic updated to handle small punctuation aspect ratios and tighten polygon clipping if needed.
- Downstream coordinate localization: Verification that tight glyph box centers correctly map to virtual touch coordinates on borderless panels.
