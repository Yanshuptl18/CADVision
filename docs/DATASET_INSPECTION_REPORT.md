# Dataset Inspection Report — Automated CAD-to-Real Inspection

**Inspection Date:** 2026-12-07  
**Inspected Local Dataset:** `AI_sample_CAD/` (`11` files total, read-only)  
**Google Drive Access:** No Google Drive connector, OAuth account, or local Drive mount was present during inspection; remote Drive cases remain uninspected until supplied locally.

---

## 1. File-by-File Inventory & Integrity Baseline

| Case ID | Relative File Path | Size (Bytes) | Format / Dimensions | SHA-256 (16 hex) | Role & Notes |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `Case1` | `AI_sample_CAD/0000.json` | 2,832 | UTF-8 JSON (`32` entries) | `F64C97772050C504` | Root key `"Mask_00_00.bmp"` matches mask file on disk |
| `Case1` | `AI_sample_CAD/FG_00.png` | 4,756,494 | `RGBA`, `4032x3024`, `uint8` | `064A6642709AA753` | Dark slate-blue synthetic CAD render on black background (`alpha=[255,255]`) |
| `Case1` | `AI_sample_CAD/Mask_00_00.bmp` | 48,771,126 | 32-bit `BGRA/BGR`, `4032x3024`, `uint8` | `0E9239DB7E463285` | Dense IDs `0..32` encoded in **Red** channel (`B=0, G=0`) |
| `Case1` | `AI_sample_CAD/BG_00.png` | 6,317,610 | `RGBA`, `4032x3024`, `uint8` | `E99F2690FE67CDC9` | Real assembly photo on patterned fabric (`alpha=[255,255]`) |
| `Case1` | `AI_sample_CAD/BG_00_TestImage.png` | 5,424,269 | `RGBA`, `4032x3024`, `uint8` | `C43DF0F9DECA8D2C` | Localized edit of `BG_00.png` (`0.85%` px changed): top-right bolt+washer painted out |
| `Case1` | `AI_sample_CAD/BG_00_TestImage2.png` | 5,512,418 | `RGBA`, `4032x3024`, `uint8` | `CFECBE27794020C5` | Localized edit of `BG_00.png` (`1.26%` px changed): top-right fastener shifted; **304 non-opaque alpha px** (`[0,255]`) |
| `Case1` | `AI_sample_CAD/BG_00_TestImage3.png` | 7,236,647 | `RGBA`, `4032x3024`, `uint8` | `D888575F897DD2A0` | Localized edit of `BG_00.png` (`0.31%` px changed): top-left bolt head scribbled/occluded |
| `TestCase2` | `AI_sample_CAD/TestCase2/0000.json` | 2,505 | UTF-8 JSON (`32` entries) | `1DE5917F5369AD77` | **Mismatch Anomaly:** root key `"0000_00.bmp"` differs from `Mask_00_00.bmp` |
| `TestCase2` | `AI_sample_CAD/TestCase2/FG_00.png` | 2,854,266 | `RGBA`, `2902x2176`, `uint8` | `78FD50523FE01CB5` | False-color CAD render (pink plate, yellow bolts, slate box; `alpha=[255,255]`) |
| `TestCase2` | `AI_sample_CAD/TestCase2/Mask_00_00.bmp` | 25,259,062 | 32-bit `BGRA/BGR`, `2902x2176`, `uint8` | `81A80E8E1984A503` | Dense IDs `0..32` encoded in **Red** channel (`B=0, G=0`) |
| `TestCase2` | `AI_sample_CAD/TestCase2/BG_00.png` | 5,790,228 | `RGBA`, `2902x2176`, `uint8` | `383C3B0207499C36` | Real photo on cushion; top two M8 plate bolts physically missing |

---

## 2. Structural Schema & Mask Encoding Findings

### JSON Structure
Both JSON files map one top-level mask-reference key to a `32`-element list of component dictionaries (`NodeId`, `Name`, `StencilValue`), with unique `StencilValue` IDs spanning `1..32` and zero gaps:
- **Inconsistency Detected:** `TestCase2/0000.json` declares `"0000_00.bmp"`, whereas the only BMP file in `TestCase2/` is `Mask_00_00.bmp`. Automated ingestion must discover mask/CAD/real roles structurally by content and directory layout rather than blindly trusting JSON filename keys.

### Segmentation Mask Encoding & Boundary Artifacts
- `cv2.imread(..., cv2.IMREAD_UNCHANGED)` returns `(H, W, 3)` `uint8` where Blue (`[:, :, 0]`) max is `0`, Green (`[:, :, 1]`) max is `0`, and Red (`[:, :, 2]`) holds integer stencil IDs `[0..32]` (`0` = background).
- **Critical Anti-Aliasing & Occlusion Discovery (3x3 Erosion Gate):**
  - **`Case1` (`30` foreground IDs present in raw Red channel, `0` unknown IDs):**
    - **`14` visibly solid components** (`SV=2, 6, 7, 8, 9, 10, 16, 22, 23, 24, 25, 26, 27, 32`) survive `3x3` erosion (`largest_eroded_cc >= 2,777 px`).
    - **`15` edge-only fragments** (`SV=1, 3, 4, 5, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 28`) collapse completely (`eroded_px == 0`, raw `18–4,333 px` 1-px perimeter slivers).
    - **`3` completely absent** (`SV=29, 30, 31`).
  - **`TestCase2` (`22` foreground IDs present in raw Red channel, `0` unknown IDs):**
    - **`8` visibly solid components** (`SV=2, 15, 19, 28, 29, 30, 31, 32`, `largest_eroded_cc >= 3,737 px`).
    - **`14` edge-only fragments** (`SV=4, 5, 7, 8, 9, 11, 14, 16, 17, 21, 22, 23, 24, 25`) collapse (`eroded_px == 0`).
    - **`10` completely absent** (`SV=1, 3, 6, 10, 12, 13, 18, 20, 26, 27`).
  - **Bounding-Box Distortion Warning:** Several visible components contain stray 1-px perimeter speckles across neighboring seams, inflating raw bboxes (`Case1 SV=6`: `1530x1177` raw vs tight washer; `TestCase2 SV=29`: `1332x872` raw vs tight bolt). Per-component morphological sanitization **before** bounding-box extraction and warping is mandatory.

---

## 3. Image Differences & Dataset Constraints

- **Case 1 Variant Forensic Diff (`BG_00_TestImage*.png` vs `BG_00.png`):**
  - `BG_00_TestImage.png`: `104,147` changed pixels (`0.85%`, `bbox=(2551, 857, 427, 303)`), upper-right `SV=10` & `SV=24` erased/inpainted.
  - `BG_00_TestImage2.png`: `154,128` changed pixels (`1.26%`, `bbox=(2550, 792, 474, 444)`), shifted upper-right bolt+washer cluster with `304` semi-transparent alpha smudge pixels (`alpha=[0, 255]`).
  - `BG_00_TestImage3.png`: `37,825` changed pixels (`0.31%`, `bbox=(1400, 948, 247, 217)`), upper-left bolt `SV=25` occluded/scribbled.
- **Physical Metrology & Generalization Limits:** No camera intrinsics, scale fiducial, 3D STEP geometry, or independent ground-truth CSV exists in `AI_sample_CAD/`. In addition, `Case1` test variants share `>98.7%` identical pixels, leaving **2 distinct physical scenes** overall.
