# Project Structure — CADVision

```text
CADVision/
├── AI_sample_CAD/                            # Read-only input cases (excluded from Git)
│   ├── 0000.json, FG_00.png, Mask_00_00.bmp, BG_00*.png
│   └── TestCase2/
│       └── 0000.json, FG_00.png, Mask_00_00.bmp, BG_00.png
├── docs/
│   ├── ARCHITECTURE.md                       # Pipeline architecture and subsystem boundaries
│   ├── DATASET_INSPECTION_REPORT.md          # Structural audit, mask channels, and integrity hashes
│   ├── PROJECT_STRUCTURE.md                  # Repository layout and module map
│   ├── TECHNICAL_METHODOLOGY.md              # CPU vision algorithms, scoring, and relocation logic
│   └── VALIDATION_STRATEGY.md                # Tier-1 automated pytest and Tier-2 benchmark protocol
├── examples/                                 # Lightweight showcase outputs referenced in README.md
├── src/
│   └── cadvision/
│       ├── __init__.py
│       ├── config.py                         # Dynamic root discovery, paths & inspection thresholds
│       ├── environment.py                    # Python/OS/CPU library version diagnostics
│       ├── data_loader.py                    # Filename-agnostic case/role/JSON/image loader
│       ├── mask_decoder.py                   # Red-channel BMP mask decoder & 3x3 erosion audit
│       ├── preprocessing.py                  # Alpha compositing, grayscale, CLAHE, Sobel & Canny
│       ├── registration.py                   # ORB/SIFT seed + masked gradient-ECC + sanity gates
│       ├── inspection.py                     # Multi-cue detector, relocation matcher & hole gate
│       ├── visualization.py                  # Annotated PNGs, overlays, diagnostics & batch grid
│       ├── reporting.py                      # Per-image & consolidated JSON/CSV/HTML reporting
│       └── pipeline.py                       # CLI batch runner (`python -m cadvision.pipeline`)
├── tests/
│   ├── test_batch_e2e.py
│   ├── test_data_loader.py
│   ├── test_inspection.py
│   ├── test_mask_decoder.py
│   └── test_registration_and_preprocessing.py
├── outputs/                                  # Runtime outputs generated locally (excluded from Git)
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```
