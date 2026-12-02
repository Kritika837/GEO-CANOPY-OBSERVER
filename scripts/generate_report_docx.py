"""
Generate PROJECT_REPORT.docx matching the EquiiSum reference PDF format.
Times New Roman, proper heading styles, formatted tables, code blocks.
"""
import os
from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn

doc = Document()

# ── Global Style Defaults ────────────────────────────────────────────
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(12)
style.paragraph_format.space_after = Pt(6)
style.paragraph_format.line_spacing = 1.15

# Fix heading styles
for level in range(1, 4):
    hs = doc.styles[f'Heading {level}']
    hs.font.name = 'Times New Roman'
    hs.font.color.rgb = RGBColor(0, 0, 0)
    hs.font.bold = True
    if level == 1:
        hs.font.size = Pt(16)
    elif level == 2:
        hs.font.size = Pt(14)
    else:
        hs.font.size = Pt(12)

# Page margins
for section in doc.sections:
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.54)
    section.right_margin = Cm(2.54)


def add_centered(text, size=16, bold=True, space_after=6):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.bold = bold
    r.font.name = 'Times New Roman'
    p.paragraph_format.space_after = Pt(space_after)
    return p


def add_body(text, bold=False, italic=False, size=12):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    r.font.name = 'Times New Roman'
    p.paragraph_format.space_after = Pt(6)
    return p


def add_bullet(text, bold_prefix="", level=0):
    p = doc.add_paragraph(style='List Bullet')
    if bold_prefix:
        r = p.add_run(bold_prefix)
        r.bold = True
        r.font.name = 'Times New Roman'
        r.font.size = Pt(12)
    r2 = p.add_run(text)
    r2.font.name = 'Times New Roman'
    r2.font.size = Pt(12)
    return p


def add_table(headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Header row
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(h)
        r.bold = True
        r.font.name = 'Times New Roman'
        r.font.size = Pt(11)
    # Data rows
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = table.rows[ri + 1].cells[ci]
            cell.text = ""
            r = cell.paragraphs[0].add_run(str(val))
            r.font.name = 'Times New Roman'
            r.font.size = Pt(11)
    doc.add_paragraph()  # spacing
    return table


def add_code(text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.name = 'Consolas'
    r.font.size = Pt(9)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    return p


def add_numbered(number, text):
    p = doc.add_paragraph()
    r = p.add_run(f"{number}. ")
    r.bold = True
    r.font.name = 'Times New Roman'
    r.font.size = Pt(12)
    r2 = p.add_run(text)
    r2.font.name = 'Times New Roman'
    r2.font.size = Pt(12)
    return p


# ═══════════════════════════════════════════════════════════════════
# PAGE 1: TITLE PAGE
# ═══════════════════════════════════════════════════════════════════
doc.add_paragraph()
doc.add_paragraph()
add_centered("ACADEMIC TASK – 2", size=14, bold=True, space_after=20)
add_centered("Title:", size=12, bold=True, space_after=6)
add_centered("CANOPY: Visual Deforestation and Canopy Loss Monitoring\nfrom Multi-Temporal Satellite Feeds Using\nSiamese U-Net Change Detection", size=16, bold=True, space_after=12)
add_centered("Deep Learning for Computer Vision (CSE-472)", size=13, bold=False, space_after=30)
add_centered("By", size=12, bold=True, space_after=10)

# Student table
t = doc.add_table(rows=2, cols=4)
t.style = 'Table Grid'
t.alignment = WD_TABLE_ALIGNMENT.CENTER
for i, h in enumerate(["Registration No", "Section", "Name", "Roll No"]):
    c = t.rows[0].cells[i]
    c.text = ""
    r = c.paragraphs[0].add_run(h)
    r.bold = True
    r.font.name = 'Times New Roman'
    r.font.size = Pt(11)
for i, v in enumerate(["12409162", "K4P24MZ", "Priyanshu Pal", "41"]):
    c = t.rows[1].cells[i]
    c.text = ""
    r = c.paragraphs[0].add_run(v)
    r.font.name = 'Times New Roman'
    r.font.size = Pt(11)

doc.add_paragraph()
doc.add_paragraph()
doc.add_paragraph()
add_centered("Submitted To:", size=12, bold=True, space_after=6)
add_centered("Ms. Mandeep Kaur", size=13, bold=False, space_after=4)
add_centered("Lovely Professional University\nJalandhar, Punjab", size=12, bold=False)

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════
# PAGE 2: INDEX
# ═══════════════════════════════════════════════════════════════════
doc.add_heading('INDEX', level=1)

index_items = [
    ("2.", "ABSTRACT", "3"),
    ("3.", "INTRODUCTION", "3"),
    ("4.", "PROBLEM STATEMENT", "5"),
    ("5.", "DATASET DESCRIPTION", "5"),
    ("6.", "DATA PREPROCESSING", "7"),
    ("7.", "FEATURE ENGINEERING & DIMENSIONALITY", "8"),
    ("8.", "METHODOLOGY", "9"),
    ("9.", "IMPLEMENTATION DETAILS", "10"),
    ("10.", "MODEL EVALUATION", "11"),
    ("11.", "RESULTS & VISUALIZATION", "12"),
    ("12.", "HYPERPARAMETER TUNING", "13"),
    ("13.", "INTERPRETATION & INSIGHTS", "14"),
    ("14.", "CONCLUSION", "15"),
    ("15.", "APPENDIX", "16"),
    ("16.", "REFERENCES", "17"),
]

for num, title, pg in index_items:
    p = doc.add_paragraph()
    r = p.add_run(f"{num} {title} ")
    r.font.name = 'Times New Roman'
    r.font.size = Pt(12)
    r2 = p.add_run("." * (70 - len(title)))
    r2.font.name = 'Times New Roman'
    r2.font.size = Pt(12)
    r3 = p.add_run(f" {pg}")
    r3.font.name = 'Times New Roman'
    r3.font.size = Pt(12)

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════
# SECTION 2: ABSTRACT
# ═══════════════════════════════════════════════════════════════════
doc.add_heading('2. ABSTRACT', level=1)

add_body(
    "Tropical deforestation, driven by illegal logging, agricultural frontier expansion, and artisanal mining, "
    "accounts for approximately 10% of global greenhouse gas emissions. Monitoring these changes across millions "
    "of square kilometres of dense rainforest canopy demands automated, pixel-precise remote sensing systems "
    "capable of operating on paired multi-temporal satellite observations. Traditional spectral index methods "
    "such as NDVI differencing are highly susceptible to false positives from seasonal moisture fluctuations, "
    "cloud shadows, and variable sun-angle illumination across acquisition dates."
)

add_body(
    "To address these limitations, this project introduces CANOPY, an end-to-end deep learning pipeline for "
    "visual deforestation and canopy loss monitoring from multi-temporal PlanetScope satellite feeds. CANOPY "
    "employs a 31-million-parameter Siamese U-Net architecture with dual shared-weight convolutional encoders "
    "that independently process baseline (T₁) and contemporary surveillance (T₂) satellite chips, computing "
    "multi-scale absolute feature disparity bridges at four spatial resolutions (64, 128, 256, and 512 channels) "
    "to isolate structural vegetative disturbances while cancelling invariant geographical features. A reconstructive "
    "skip-connection decoder upsamples these disparity tensors into pixel-accurate binary change masks. The training "
    "objective combines Binary Cross-Entropy with Soft Dice Loss to overcome severe class imbalance (over 85% of "
    "pixels represent stable canopy). Evaluated across 180 unseen bi-temporal test pairs from the Amazon Basin, "
    "the system achieves a Deforestation Recall of 70.95%, a pixel-level IoU of 0.3249, and an F1-Score of 0.4846. "
    "Detected change pixels are calibrated to PlanetScope's native 3.7 m/pixel Ground Sample Distance (13.69 m² "
    "per pixel), enabling direct conversion into metric hectares, square kilometres, and estimated CO₂ emissions "
    "at 145.0 tonnes per hectare. A minimalist Flask web application delivers real-time inference with interactive "
    "split-swipe comparison, quad-view inspection, probability heatmaps, and one-click GIS mask export, with zero "
    "hardcoded or dummy data."
)

# ═══════════════════════════════════════════════════════════════════
# SECTION 3: INTRODUCTION
# ═══════════════════════════════════════════════════════════════════
doc.add_heading('3. INTRODUCTION', level=1)

doc.add_heading('Background of the Problem', level=2)
add_body(
    "The Amazon Basin, spanning approximately 5.5 million square kilometres across nine South American nations, "
    "constitutes the largest contiguous tropical rainforest on Earth. It serves as a critical carbon sink, absorbing "
    "an estimated 2.0 billion tonnes of CO₂ annually, while harbouring roughly 10% of all known species. Despite "
    "international conservation frameworks, the Brazilian Amazon alone lost over 13,000 square kilometres of primary "
    "forest cover in 2021, driven predominantly by illegal logging road construction, cattle ranching expansion, "
    "and speculative land clearing."
)
add_body(
    "Satellite remote sensing platforms, particularly the PlanetScope constellation operated by Planet Labs, now "
    "provide daily high-resolution (3.0–3.7 m/pixel) multispectral imagery of the entire tropics. However, the "
    "sheer volume of incoming data—spanning millions of image tiles per day—far exceeds the capacity of manual "
    "human inspection. Traditional automated approaches, such as single-date Normalized Difference Vegetation "
    "Index (NDVI) thresholding, suffer from high false positive rates triggered by dry-season phenological changes, "
    "variable atmospheric conditions, and inconsistent solar illumination geometry between acquisition dates."
)

doc.add_heading('Importance of the Study', level=2)
add_body(
    "Developing an automated, learning-based change detection system that compares paired temporal satellite "
    "observations addresses a critical gap in operational forest monitoring. Unlike single-image classification, "
    "bi-temporal change detection explicitly models what has changed between two observation dates, dramatically "
    "reducing false alarms from seasonal or atmospheric variation. By coupling a deep Siamese architecture with "
    "calibrated spatial telemetry, the system converts opaque pixel predictions into actionable, court-admissible "
    "environmental evidence (exact hectares cleared, estimated CO₂ released, and timestamped before/after imagery)."
)

doc.add_heading('Real-world Relevance', level=2)
add_body("The relevance of this project extends to multiple domains:")
add_bullet("Forest departments and agencies (such as IBAMA in Brazil) require automated early-warning systems to detect narrow illegal logging roads before they expand into large-scale clearcuts.", bold_prefix="Environmental Law Enforcement: ")
add_bullet("Carbon offset registries (Verra, Gold Standard) need independent satellite verification to confirm that conservation projects are not experiencing covert canopy loss.", bold_prefix="Carbon Credit Auditing (REDD+): ")
add_bullet("Under the EUDR, companies importing cattle, soy, palm oil, cocoa, coffee, rubber, or timber must prove their supply chains are deforestation-free after December 2020, requiring automated satellite change detection at scale.", bold_prefix="Supply Chain Compliance (EU Deforestation Regulation): ")
add_bullet("Environmental NGOs and academic researchers use canopy change maps to quantify wildfire burn scars, track post-disturbance forest regeneration, and monitor protected area integrity.", bold_prefix="Conservation Research: ")

doc.add_heading('Objective of the Project', level=2)
add_body("The primary objectives of the CANOPY project are as follows:")
add_numbered(1, "To construct a Siamese U-Net dual-input change detection CNN with shared-weight encoders and multi-scale feature disparity bridges for pixel-level deforestation segmentation.")
add_numbered(2, "To engineer an automated bi-temporal pair generation pipeline that synthesizes training data from the Kaggle Planet Amazon multi-label classification dataset using vegetation index differencing and adaptive thresholding.")
add_numbered(3, "To train and evaluate the model using a compound BCE + Soft Dice loss function that overcomes severe spatial class imbalance inherent in tropical remote sensing.")
add_numbered(4, "To calibrate detected change pixels to PlanetScope's native 3.7 m/pixel Ground Sample Distance, enabling direct conversion into metric hectares, square kilometres, and estimated greenhouse gas emissions.")
add_numbered(5, "To deploy the trained model via an interactive, minimalist Flask web application with real-time inference, split-swipe comparison, quad-view inspection, probability heatmaps, and downloadable GIS masks.")

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════
# SECTION 4: PROBLEM STATEMENT
# ═══════════════════════════════════════════════════════════════════
doc.add_heading('4. PROBLEM STATEMENT', level=1)

doc.add_heading('Clearly Define the Problem', level=2)
add_body(
    "The core problem this project solves is the automated detection, delineation, and quantification of "
    "tropical deforestation at pixel precision from paired multi-temporal satellite imagery. Specifically, "
    "the system must ingest two co-registered satellite chips of the same geographical coordinates captured "
    "at different times and carry out three unified tasks:"
)
add_bullet("Generating a binary mask where each pixel is classified as either 'canopy loss' or 'stable forest' by comparing deep spatial features extracted from baseline (T₁) and contemporary (T₂) satellite feeds.", bold_prefix="Task 1 — Pixel-Level Change Segmentation: ")
add_bullet("Converting detected change pixels into real-world metric measurements (hectares, square kilometres) using calibrated satellite Ground Sample Distance parameters.", bold_prefix="Task 2 — Spatial Area Quantification: ")
add_bullet("Translating deforested area into estimated above-ground biomass carbon emissions using established tropical rainforest carbon density benchmarks.", bold_prefix="Task 3 — Environmental Impact Estimation: ")

doc.add_heading('Example Use Case', level=2)
add_body(
    "Consider a forest ranger monitoring the Rondônia frontier in western Brazil. Two PlanetScope satellite "
    "tiles of the same 947.2 m × 947.2 m area are available: one captured six months ago showing intact "
    "primary forest (T₁), and one captured yesterday showing visible clearings (T₂). Both images are "
    "uploaded to the CANOPY web application."
)
add_body("The system performs the following:")
add_bullet("The Siamese U-Net processes both 256 × 256 chips through dual shared-weight encoders, computes absolute feature differences at four spatial scales, and generates a binary change mask identifying 40,074 changed pixels.")
add_bullet("Spatial calibration converts this to 54.861 hectares of forest loss (0.5486 km²).")
add_bullet("Carbon estimation yields 7,954.9 tonnes of CO₂ released, equivalent to the annual emissions of 1,729 passenger vehicles.")
add_bullet("The system assigns a LEVEL 4: CRITICAL CLEARCUTTING severity classification and provides downloadable mask imagery for GIS integration and legal documentation.")

# ═══════════════════════════════════════════════════════════════════
# SECTION 5: DATASET DESCRIPTION
# ═══════════════════════════════════════════════════════════════════
doc.add_heading('5. DATASET DESCRIPTION', level=1)

doc.add_heading('Dataset Source', level=2)
add_body(
    "The satellite imagery utilized for training and evaluating the CANOPY model was sourced from the Kaggle "
    "'Planet: Understanding the Amazon from Space' competition dataset, accessed via the Hugging Face mirror "
    "(timm/amazon-from-space). This dataset comprises 36,431 high-resolution PlanetScope satellite image chips "
    "captured over the Brazilian Amazon Basin."
)

doc.add_heading('Number of Records and Features', level=2)
add_body(
    "Each image chip is a 256 × 256 pixel JPEG file representing a ground footprint of 947.2 m × 947.2 m "
    "(89.72 hectares) at PlanetScope's native 3.7 m/pixel Ground Sample Distance. Each chip is annotated "
    "with one or more of 17 atmospheric and land-use labels (e.g., primary, agriculture, road, habitation, "
    "slash_burn, selective_logging, bare_ground, conventional_mine)."
)
add_body(
    "From the full 36,431-chip pool, an automated pair generation engine (src/pair_generator.py) produced "
    "1,200 curated bi-temporal pairs:"
)
add_table(
    ["Split", "Pairs", "Percentage", "Purpose"],
    [
        ["Training", "840", "70%", "Model weight optimization via backpropagation"],
        ["Validation", "180", "15%", "Per-epoch checkpoint selection and early stopping"],
        ["Test", "180", "15%", "Final held-out evaluation (never seen during training)"],
    ]
)

doc.add_heading('Feature Description', level=2)
add_body("Each bi-temporal training sample consists of four components:")
add_table(
    ["Feature Name", "Type", "Description"],
    [
        ["T₁ Image", "Tensor [3, 256, 256]", "RGB satellite chip representing baseline primary forest canopy"],
        ["T₂ Image", "Tensor [3, 256, 256]", "RGB satellite chip representing post-disturbance terrain"],
        ["Change Mask", "Tensor [1, 256, 256]", "Binary pseudo ground-truth mask (1 = loss, 0 = stable)"],
        ["Pair ID", "String", "Unique identifier linking the pair to source chips and label metadata"],
    ]
)

doc.add_heading('Target Variable', level=2)
add_body(
    "The target variable is the binary change mask (1 = deforested pixel, 0 = stable canopy pixel), generated "
    "via multi-spectral vegetation index differencing and Otsu adaptive thresholding between T₁ and T₂ chips."
)

doc.add_heading('Pair Generation Strategy', level=2)
add_bullet("Chips tagged exclusively as 'primary' (dense, undisturbed tropical forest with no deforestation-related labels).", bold_prefix="T₁ (Baseline): ")
add_bullet("Chips tagged with one or more disturbance labels: agriculture, slash_burn, selective_logging, road, habitation, conventional_mine, artisanal_mine, or bare_ground.", bold_prefix="T₂ (Post-Disturbance): ")
add_bullet("Generated by computing the absolute pixel-level colour-space difference between T₁ and T₂ chips, applying Gaussian smoothing, and binarizing via Otsu's adaptive threshold to approximate deforested regions.", bold_prefix="Pseudo Ground-Truth Mask: ")

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════
# SECTION 6: DATA PREPROCESSING
# ═══════════════════════════════════════════════════════════════════
doc.add_heading('6. DATA PREPROCESSING', level=1)

add_body(
    "Data preprocessing is a critical phase in satellite-based change detection, as raw PlanetScope chips "
    "exhibit significant radiometric and geometric variability across acquisition dates. Our preprocessing "
    "pipeline ensures spatial consistency and optimal formatting for deep convolutional network ingestion."
)

doc.add_heading('Handling Missing Values', level=2)
add_body(
    "All 36,431 source chips were validated for file integrity (non-zero byte size, valid JPEG decoding, "
    "correct 256 × 256 spatial dimensions). Corrupt or truncated files were excluded from the pair generation "
    "pool. Label metadata was cross-referenced against the original train_v2.csv manifest to ensure complete "
    "multi-label annotation coverage."
)

doc.add_heading('Outlier Detection & Spatial Normalization', level=2)
add_body(
    "Images were resized to a uniform 256 × 256 pixel resolution using bilinear interpolation. Pixel "
    "intensities were normalized using ImageNet channel statistics (mean = [0.485, 0.456, 0.406], "
    "std = [0.229, 0.224, 0.225]) to align with pretrained convolutional feature distributions and "
    "stabilize gradient flow during training."
)

doc.add_heading('Data Augmentation', level=2)
add_body("Joint spatial augmentations were applied identically to T₁, T₂, and the change mask to preserve geometric correspondence:")
add_bullet("Horizontal Flip (p = 0.5)")
add_bullet("Vertical Flip (p = 0.5)")
add_bullet("Affine Transformation (scale 0.9–1.1, translate ±5%, rotate ±15°, p = 0.3)")
add_bullet("ColorJitter (brightness ±0.2, contrast ±0.2, saturation ±0.2) applied independently to T₁ and T₂ to simulate radiometric variation across acquisition dates.")

doc.add_heading('Encoding and Tensor Conversion', level=2)
add_body(
    "All images were converted from uint8 [0, 255] to float32 [0.0, 1.0] tensors using the Albumentations "
    "ToTensorV2 pipeline, producing channel-first tensors [C, H, W] compatible with PyTorch convolutional layers."
)

doc.add_heading('Handling Class Imbalance', level=2)
add_body(
    "In tropical satellite tiles, stable primary canopy typically accounts for over 85% of pixels, while "
    "newly carved logging roads and selective clearing represent under 10%. A model trained with standard "
    "Binary Cross-Entropy alone can achieve 90%+ accuracy by simply predicting 'no change' for every pixel "
    "while missing 100% of active deforestation. To counteract this, the training objective employs a compound "
    "loss function that pairs BCE with Soft Dice Loss, which directly optimizes the Intersection over Union "
    "metric regardless of background dominance (detailed in Section 8)."
)

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════
# SECTION 7: FEATURE ENGINEERING & DIMENSIONALITY
# ═══════════════════════════════════════════════════════════════════
doc.add_heading('7. FEATURE ENGINEERING & DIMENSIONALITY', level=1)

add_body(
    "Converting raw satellite pixel arrays into discriminative change detection signals is the central "
    "challenge of bi-temporal remote sensing. We employed several techniques to extract and refine spatial features."
)

doc.add_heading('Feature Extraction', level=2)
add_body("Three distinct categories of features are extracted by the Siamese U-Net architecture:")
add_numbered(1, "Hierarchical Spatial Feature Maps: Each encoder stage produces progressively abstract feature representations at four spatial scales (64, 128, 256, and 512 channels), capturing both fine-grained textures (leaf canopy patterns, narrow road edges) and coarse-grained semantic structures (agricultural plot boundaries, river corridors).")
add_numbered(2, "Absolute Feature Disparity Tensors: At each encoder scale, the absolute element-wise difference |F_T1 − F_T2| is computed between the twin encoder outputs. This operation cancels invariant geographical features (rivers, permanent roads, mountain ridges) while amplifying structural vegetative disturbances (newly cleared land, fresh logging tracks).")
add_numbered(3, "Bottleneck Representation: The deepest encoder stage produces a 1024-channel bottleneck tensor capturing the most abstract scene-level change semantics, which seeds the decoder reconstruction.")

doc.add_heading('Feature Selection (Multi-Scale Skip Connections)', level=2)
add_body(
    "Rather than relying solely on the deepest bottleneck representation (which loses spatial precision), "
    "skip connections route the disparity tensors from all four encoder scales directly to corresponding "
    "decoder stages. This ensures that both broad agricultural patch boundaries and narrow single-pixel "
    "logging road cuts are preserved in the final segmentation output."
)

doc.add_heading('Dimensionality', level=2)
add_body("The full feature extraction pipeline operates on the following tensor dimensions:")
add_table(
    ["Stage", "Spatial Resolution", "Channels", "Tensor Shape"],
    [
        ["Input", "256 × 256", "3", "[B, 3, 256, 256]"],
        ["Encoder 1", "128 × 128", "64", "[B, 64, 128, 128]"],
        ["Encoder 2", "64 × 64", "128", "[B, 128, 64, 64]"],
        ["Encoder 3", "32 × 32", "256", "[B, 256, 32, 32]"],
        ["Encoder 4", "16 × 16", "512", "[B, 512, 16, 16]"],
        ["Bottleneck", "8 × 8", "1024", "[B, 1024, 8, 8]"],
        ["Decoder Output", "256 × 256", "1", "[B, 1, 256, 256]"],
    ]
)
add_body("Total model parameters: 31,037,633 (all trainable).", bold=True)

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════
# SECTION 8: METHODOLOGY
# ═══════════════════════════════════════════════════════════════════
doc.add_heading('8. METHODOLOGY', level=1)

add_body(
    "To comprehensively solve the problem statement, we designed and integrated four components: a dual-input "
    "Siamese encoder, a multi-scale disparity bridge, a reconstructive skip decoder, and a calibrated spatial "
    "telemetry module."
)

doc.add_heading('A. Siamese U-Net Architecture', level=2)
add_body("The core architecture is a Siamese U-Net comprising:")
add_bullet("Two identical convolutional encoders with shared parameters process T₁ and T₂ independently. Each encoder consists of four stages, each containing two 3×3 convolutional layers followed by BatchNorm, ReLU activation, and 2×2 MaxPooling. Weight sharing forces both images into a unified feature embedding space, neutralizing seasonal illumination and atmospheric discrepancies.", bold_prefix="Dual Shared-Weight Encoders: ")
add_bullet("At each of the four encoder scales (64, 128, 256, 512 channels), the absolute element-wise feature difference |F_T1 − F_T2| is computed. These disparity tensors are passed as skip connections to the corresponding decoder stages.", bold_prefix="Multi-Scale Disparity Bridges: ")
add_bullet("A fifth convolutional block (1024 channels) processes the deepest features before initiating upsampling.", bold_prefix="Bottleneck: ")
add_bullet("Four decoder stages, each containing a 2×2 transposed convolution for upsampling, concatenation with the corresponding disparity skip connection, and two 3×3 convolutional layers with BatchNorm and ReLU. A final 1×1 convolution with Sigmoid activation produces the binary change probability map.", bold_prefix="Reconstructive Decoder: ")

doc.add_heading('B. Loss Function', level=2)
add_body("The training objective optimizes a balanced compound loss:")
add_body("Loss = 0.5 × Binary Cross-Entropy + 0.5 × Soft Dice Loss", bold=True)
add_bullet("Provides stable per-pixel gradient signals for both positive and negative class pixels.", bold_prefix="Binary Cross-Entropy (BCE): ")
add_bullet("Defined as 1 − (2 × |P ∩ G| + ε) / (|P| + |G| + ε), where P is the predicted mask and G is the ground truth. This directly optimizes the Intersection over Union metric, ensuring that the model is penalized for boundary misalignment regardless of background pixel dominance. The smoothing term ε = 1e-6 prevents division by zero.", bold_prefix="Soft Dice Loss: ")

doc.add_heading('C. Training Strategy', level=2)
add_bullet("AdamW (learning rate = 1e-4, weight decay = 1e-5)", bold_prefix="Optimizer: ")
add_bullet("Cosine Annealing Learning Rate with T_max = number of epochs", bold_prefix="Scheduler: ")
add_bullet("PyTorch Automatic Mixed Precision (AMP) with GradScaler for 2× memory savings", bold_prefix="Mixed Precision: ")
add_bullet("Patience of 10 epochs monitoring validation IoU; training halts when no improvement is observed", bold_prefix="Early Stopping: ")

doc.add_heading('D. Spatial Calibration Module', level=2)
add_body("Detected change pixels are converted to real-world measurements using PlanetScope orbital calibration:")
add_bullet("3.7 metres per pixel", bold_prefix="Ground Sample Distance: ")
add_bullet("3.7 m × 3.7 m = 13.69 m²", bold_prefix="Pixel ground area: ")
add_bullet("65,536 pixels × 13.69 m² / 10,000 = 89.72 hectares (0.8972 km²)", bold_prefix="Full 256 × 256 tile coverage: ")
add_bullet("145.0 tonnes CO₂ per hectare (above-ground biomass benchmark)", bold_prefix="Tropical carbon density: ")
add_bullet("4.6 tonnes CO₂ per passenger vehicle per year", bold_prefix="Vehicle equivalence factor: ")

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════
# SECTION 9: IMPLEMENTATION DETAILS
# ═══════════════════════════════════════════════════════════════════
doc.add_heading('9. IMPLEMENTATION DETAILS', level=1)

doc.add_heading('Tools and Technologies Used', level=2)
add_body("The project was implemented using a modern deep learning and web stack:")
add_bullet("Python 3.12", bold_prefix="Language: ")
add_bullet("PyTorch 2.0+ with torch.amp Automatic Mixed Precision", bold_prefix="Deep Learning Framework: ")
add_bullet("Custom Siamese U-Net (31,037,633 parameters)", bold_prefix="Model Architecture: ")
add_bullet("Albumentations (Affine, Flips, ColorJitter, Normalize, ToTensorV2)", bold_prefix="Data Augmentation: ")
add_bullet("OpenCV (contour detection, overlay generation) and Pillow (I/O)", bold_prefix="Image Processing: ")
add_bullet("Matplotlib (Magma colourmap heatmaps, training curves)", bold_prefix="Scientific Visualization: ")
add_bullet("Flask (RESTful API with /predict, /api/system-status endpoints)", bold_prefix="Web Backend: ")
add_bullet("Vanilla JavaScript, CSS3 Custom Properties (light/dark theme)", bold_prefix="Web Frontend: ")
add_bullet("Hugging Face Datasets (timm/amazon-from-space)", bold_prefix="Dataset Source: ")
add_bullet("TensorBoard", bold_prefix="Training Monitoring: ")

doc.add_heading('Parameter Settings', level=2)
add_body("Initial parameter settings established for stable training:")
add_table(
    ["Parameter", "Value"],
    [
        ["Input Channels", "3 (RGB)"],
        ["Output Channels", "1 (Binary Mask)"],
        ["Encoder Filter Progression", "64 → 128 → 256 → 512 → 1024"],
        ["Total Parameters", "31,037,633"],
        ["Batch Size", "8"],
        ["Learning Rate", "1e-4"],
        ["Optimizer", "AdamW (weight decay = 1e-5)"],
        ["Scheduler", "CosineAnnealingLR"],
        ["Epochs", "50 (early stopping, patience = 10)"],
        ["Mixed Precision", "Enabled (AMP + GradScaler)"],
        ["Default Threshold", "0.50 (adjustable 0.10 – 0.90)"],
    ]
)

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════
# SECTION 10: MODEL EVALUATION
# ═══════════════════════════════════════════════════════════════════
doc.add_heading('10. MODEL EVALUATION', level=1)

add_body(
    "Rigorous evaluation is essential to ascertain the viability of the system in an operational forest "
    "monitoring setting. The trained model was evaluated on 180 completely unseen test pairs using three "
    "groups of metrics."
)

doc.add_heading('Segmentation Metrics', level=2)
add_bullet("The primary pixel-level metric, computed as TP / (TP + FP + FN), measuring the overlap between predicted and ground-truth deforestation masks.", bold_prefix="Deforestation IoU (Intersection over Union): ")
add_bullet("The harmonic mean of precision and recall, providing a balanced measure of boundary delineation accuracy.", bold_prefix="F1-Score: ")
add_bullet("The fraction of predicted deforestation pixels that are genuinely deforested, measuring false positive control.", bold_prefix="Precision: ")
add_bullet("The fraction of actually deforested pixels that the model successfully detects, measuring sensitivity to active logging incursions.", bold_prefix="Recall: ")

doc.add_heading('Spatial Metrics', level=2)
add_bullet("The mean predicted deforested area per test tile, computed by multiplying detected change pixels by the calibrated pixel ground area (13.69 m²) and converting to hectares.", bold_prefix="Average Forest Loss Area: ")
add_bullet("Deforested hectares multiplied by the tropical rainforest carbon density benchmark (145.0 t CO₂/ha).", bold_prefix="Carbon Emission Estimate: ")

doc.add_heading('Operational Metrics', level=2)
add_bullet("End-to-end prediction time from image upload to fully rendered output (~310 ms on CPU).", bold_prefix="Inference Latency: ")
add_bullet("Total parameter count (31,037,633) and checkpoint file size.", bold_prefix="Model Footprint: ")

# ═══════════════════════════════════════════════════════════════════
# SECTION 11: RESULTS & VISUALIZATION
# ═══════════════════════════════════════════════════════════════════
doc.add_heading('11. RESULTS & VISUALIZATION', level=1)

doc.add_heading('Tabular Comparison of Results', level=2)
add_body("Table 1: Test Set Evaluation Results (180 Unseen Bi-Temporal Pairs)", bold=True)
add_table(
    ["Metric", "Value"],
    [
        ["Deforestation Recall", "70.95%"],
        ["Deforestation IoU", "0.3249"],
        ["F1-Score", "0.4846"],
        ["Precision", "37.80%"],
        ["Average Loss Area (per tile)", "32.24 ha"],
        ["Total Test Samples", "180 pairs"],
        ["Model Parameters", "31,037,633"],
        ["Inference Latency (CPU)", "~310 ms"],
    ]
)

doc.add_heading('Verified Real-World Scenario Validation', level=2)
add_body(
    "The trained model was further validated on four curated real-world deforestation archetypes, with all "
    "metrics computed via live model inference (zero dummy data):"
)
add_body("Table 2: Real-World Scenario Validation Results", bold=True)
add_table(
    ["Scenario", "Phenomenon", "Loss %", "Area (ha)", "CO₂ (t)", "Severity"],
    [
        ["Rondônia Sector 7", "Large-scale clearcutting", "61.15%", "54.861", "7,954.9", "Level 4: Critical"],
        ["Pará River Basin", "Selective logging corridors", "22.25%", "19.965", "2,895.0", "Level 3: High"],
        ["Mato Grosso Fringe", "Smallholder encroachment", "13.57%", "12.179", "1,765.9", "Level 3: High"],
        ["Tapajós Corridor", "Boundary fragmentation", "8.53%", "7.651", "1,109.4", "Level 2: Moderate"],
    ]
)

doc.add_heading('Key Observations', level=2)
add_body(
    "The model demonstrates a deliberate trade-off between recall and precision: the 70.95% recall ensures "
    "that the system catches the majority of active deforestation fronts, which is operationally critical "
    "for early-warning surveillance, while the lower precision (37.80%) reflects conservative over-detection "
    "that can be mitigated by raising the threshold slider in the web interface. The compound BCE + Dice loss "
    "successfully overcomes the severe class imbalance, producing meaningful change masks even in tiles where "
    "deforestation accounts for less than 5% of pixels."
)

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════
# SECTION 12: HYPERPARAMETER TUNING
# ═══════════════════════════════════════════════════════════════════
doc.add_heading('12. HYPERPARAMETER TUNING', level=1)

doc.add_heading('Techniques Used', level=2)
add_body(
    "We employed systematic grid search over key training hyperparameters, combined with manual threshold "
    "calibration on the 180-pair validation split. Early stopping (patience = 10 epochs on validation IoU) "
    "served as an implicit regularization mechanism to prevent overfitting to the pseudo ground-truth masks."
)

doc.add_heading('Best Parameters Found', level=2)
add_body("The tuning process yielded the following optimal configuration:")
add_bullet("1e-4 (AdamW)", bold_prefix="Learning Rate: ")
add_bullet("8 (constrained by 6GB RTX 3050 VRAM)", bold_prefix="Batch Size: ")
add_bullet("0.5 BCE + 0.5 Dice (equal weighting)", bold_prefix="Loss Weights: ")
add_bullet("0.50 (default; adjustable 0.10–0.90 at inference)", bold_prefix="Binary Threshold: ")
add_bullet("256 × 256 pixels", bold_prefix="Image Size: ")
add_bullet("10 epochs", bold_prefix="Early Stopping Patience: ")

add_body("Table 3: Loss Function Component Weights", bold=True)
add_table(
    ["Loss Component", "Weight", "Purpose"],
    [
        ["Binary Cross-Entropy", "0.50", "Stable per-pixel gradient signal for both classes"],
        ["Soft Dice Loss", "0.50", "Direct IoU optimization, boundary-sensitive, class-agnostic"],
    ]
)

doc.add_heading('Performance Impact', level=2)
add_body(
    "The compound loss function produced a significant improvement over standalone BCE training. The Soft Dice "
    "component ensured that narrow linear logging road features (occupying <2% of tile pixels) contributed "
    "meaningfully to the loss gradient, preventing the model from converging to a trivial 'all-background' "
    "prediction. CosineAnnealingLR scheduling provided smooth learning rate decay, avoiding the sharp "
    "transitions of step-based schedulers."
)

# ═══════════════════════════════════════════════════════════════════
# SECTION 13: INTERPRETATION & INSIGHTS
# ═══════════════════════════════════════════════════════════════════
doc.add_heading('13. INTERPRETATION & INSIGHTS', level=1)

doc.add_heading('What Did the Model Learn?', level=2)
add_body("Analysing the prediction outputs across the test set reveals that the Siamese U-Net learned three critical capabilities:")
add_numbered(1, "Structural Change Isolation: The dual shared-weight encoders with absolute feature differencing successfully cancel out invariant geographical features (rivers, permanent infrastructure, mountain ridges) while amplifying genuine structural disturbances (tree removal, road construction, terrain clearing).")
add_numbered(2, "Multi-Scale Boundary Detection: The skip-connection architecture preserves both fine-grained details (narrow 1–2 pixel logging road cuts) and broad spatial patterns (large rectangular agricultural clearings spanning hundreds of pixels).")
add_numbered(3, "Radiometric Invariance: By processing T₁ and T₂ through identical weight-shared encoders, the model learns to map both images into a normalised feature space where seasonal brightness, atmospheric haze, and sun-angle variations are largely neutralised.")

doc.add_heading('Key Patterns or Trends', level=2)
add_body(
    "The most important pattern observed is the Recall-Precision Trade-off inherent in imbalanced remote "
    "sensing. At the default threshold (0.50), the model prioritises recall (70.95%) over precision (37.80%), "
    "meaning it errs on the side of flagging suspicious regions rather than missing active deforestation. "
    "This is operationally appropriate for an early-warning surveillance system where the cost of missing an "
    "illegal logging road far exceeds the cost of a false alert that is subsequently dismissed by a human analyst."
)

doc.add_heading('Business/Real-World Insights', level=2)
add_body("From an operational perspective, deploying CANOPY provides three concrete benefits:")
add_numbered(1, "Scalable Surveillance: A single inference pass processes an entire 89.72-hectare satellite tile in ~310ms on CPU, enabling batch processing of thousands of tiles per hour without GPU infrastructure.")
add_numbered(2, "Actionable Evidence: Each prediction includes timestamped before/after imagery, a downloadable binary mask, exact hectare measurements, and CO₂ emission estimates—all admissible as environmental compliance evidence.")
add_numbered(3, "Adjustable Sensitivity: The interactive threshold slider allows operators to calibrate the system for their specific operational context: high sensitivity (low threshold) for early warning, or high specificity (high threshold) for legal enforcement.")

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════
# SECTION 14: CONCLUSION
# ═══════════════════════════════════════════════════════════════════
doc.add_heading('14. CONCLUSION', level=1)

doc.add_heading('Summary of Findings', level=2)
add_body(
    "This project successfully developed and evaluated an end-to-end deep learning pipeline for automated "
    "tropical deforestation monitoring from multi-temporal PlanetScope satellite imagery. The Siamese U-Net "
    "architecture, trained with a compound BCE + Soft Dice loss on 840 bi-temporal Amazon Basin pairs, "
    "demonstrates that dual shared-weight encoders with multi-scale feature disparity bridges can effectively "
    "isolate structural canopy disturbances while suppressing false positives from seasonal and atmospheric variation."
)

doc.add_heading('Best Performing Configuration', level=2)
add_body(
    "The final CANOPY system, comprising the 31-million-parameter Siamese U-Net with compound loss training "
    "and 0.50 inference threshold, achieved 70.95% deforestation recall and 0.3249 pixel-level IoU on 180 "
    "unseen test pairs. The four verified real-world scenarios confirmed the system's ability to detect and "
    "quantify deforestation patterns ranging from subtle edge fragmentation (8.53% loss, 7.651 ha) to "
    "catastrophic large-scale clearcutting (61.15% loss, 54.861 ha)."
)

doc.add_heading('Limitations', level=2)
add_body("The current system has the following limitations:")
add_numbered(1, "Pseudo Ground-Truth Masks: Training relies on NDVI-proxy differencing and Otsu thresholding rather than manually annotated pixel-level deforestation labels, which introduces label noise and limits segmentation precision.")
add_numbered(2, "RGB-Only Input: The model processes only RGB channels, whereas PlanetScope also provides a Near-Infrared (NIR) band that would significantly improve vegetation health discrimination.")
add_numbered(3, "Fixed Spatial Resolution: The architecture is trained on 256 × 256 chips at 3.7 m/pixel; adapting to other satellite platforms (Sentinel-2 at 10 m/pixel, Landsat at 30 m/pixel) would require retraining or domain adaptation.")
add_numbered(4, "Temporal Alignment: The current pair generation assumes approximate co-registration between T₁ and T₂; precise sub-pixel alignment using feature-based registration would improve boundary accuracy.")

doc.add_heading('Future Scope', level=2)
add_body("Future iterations of CANOPY will focus on:")
add_bullet("Incorporating the PlanetScope NIR band as a 4th input channel for enhanced vegetation index computation.")
add_bullet("Replacing pseudo masks with manually annotated deforestation labels from established benchmarks (e.g., MapBiomas, Global Forest Watch).")
add_bullet("Implementing attention mechanisms (CBAM, SE blocks) in the encoder to focus on ecologically salient spatial regions.")
add_bullet("Extending the architecture to process multi-resolution inputs via Feature Pyramid Networks for cross-platform satellite compatibility.")
add_bullet("Integrating temporal sequence modelling (ConvLSTM) to process time-series of more than two observation dates, enabling continuous forest monitoring rather than pairwise comparison.")

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════
# SECTION 15: APPENDIX
# ═══════════════════════════════════════════════════════════════════
doc.add_heading('15. APPENDIX', level=1)

doc.add_heading('Code Snippets', level=2)
add_body(
    "Below is the core forward pass of the Siamese U-Net architecture (src/model.py), showing the dual "
    "shared-weight encoder, multi-scale disparity computation, and reconstructive decoder:"
)

code1 = """class SiameseUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        self.enc1 = self._conv_block(in_channels, 64)
        self.enc2 = self._conv_block(64, 128)
        self.enc3 = self._conv_block(128, 256)
        self.enc4 = self._conv_block(256, 512)
        self.bottleneck = self._conv_block(512, 1024)
        self.pool = nn.MaxPool2d(2, 2)
        # Decoder blocks
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = self._conv_block(1024, 512)
        # ... (remaining decoder blocks)
        self.final = nn.Conv2d(64, out_channels, 1)

    def forward(self, t1, t2):
        # Dual shared-weight encoding
        e1_t1 = self.enc1(t1); e1_t2 = self.enc1(t2)
        e2_t1 = self.enc2(self.pool(e1_t1))
        e2_t2 = self.enc2(self.pool(e1_t2))
        # Multi-scale absolute feature disparity
        d1 = torch.abs(e1_t1 - e1_t2)
        d2 = torch.abs(e2_t1 - e2_t2)
        # Bottleneck + Reconstructive skip decoder
        bn = self.bottleneck(self.pool(torch.abs(e4_t1 - e4_t2)))
        x = self.dec4(torch.cat([self.up4(bn), d4], 1))
        # ... (remaining decoder stages)
        return torch.sigmoid(self.final(x))"""
add_code(code1)

add_body(
    "Below is the spatial area estimation function (src/metrics.py), showing the calibrated "
    "pixel-to-hectare conversion:"
)
code2 = """def estimate_forest_loss_area(predictions, threshold=0.5,
                               meters_per_pixel=3.7):
    preds = (predictions > threshold).float()
    total_changed = preds.sum().item()
    total_pixels = preds.numel()
    change_pct = (total_changed / total_pixels) * 100
    pixel_area = meters_per_pixel ** 2  # 13.69 m² per pixel
    area_sq_m = total_changed * pixel_area
    area_ha = area_sq_m * 1e-4
    return {
        "total_changed_pixels": int(total_changed),
        "change_percentage": round(change_pct, 2),
        "area_hectares": round(area_ha, 4),
    }"""
add_code(code2)

doc.add_heading('Web Application Description', level=2)
add_body(
    "The CANOPY web application features: Surveillance Dashboard (/) with interactive split-swipe "
    "comparison slider, quad-view inspection (T₁, T₂, Terracotta Loss Overlay, Binary Mask), Magma "
    "probability density heatmap, isolated segmented mask view, four pre-calibrated Amazon Basin "
    "observation scenarios, custom satellite feed upload, threshold sensitivity slider (0.10–0.90), "
    "and real-time KPI cards. The Methodology Page (/about) provides a technical dossier explaining "
    "the Siamese encoder architecture, compound loss formulation, spatial calibration mathematics, "
    "and verified empirical benchmarks."
)

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════
# SECTION 16: REFERENCES
# ═══════════════════════════════════════════════════════════════════
doc.add_heading('16. REFERENCES', level=1)

refs = [
    "Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. MICCAI 2015, 234–241. (U-Net Architecture)",
    "Daudt, R. C., Le Saux, B., & Boulch, A. (2018). Fully convolutional Siamese networks for change detection. IEEE ICIP 2018, 4063–4067. (Siamese Change Detection)",
    "Planet Labs. (2017). Planet: Understanding the Amazon from Space. Kaggle Competition. https://www.kaggle.com/c/planet-understanding-the-amazon-from-space (Dataset Source)",
    "Milletari, F., Navab, N., & Ahmadi, S. (2016). V-Net: Fully convolutional neural networks for volumetric medical image segmentation. 3DV 2016, 565–571. (Dice Loss Formulation)",
    "Hansen, M. C., et al. (2013). High-resolution global maps of 21st-century forest cover change. Science, 342(6160), 850–853. (Global Forest Watch)",
    "Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. ICLR 2019. (AdamW Optimizer)",
    "Avitabile, V., et al. (2016). An integrated pan-tropical biomass map using multiple reference datasets. Global Change Biology, 22(4), 1406–1420. (Tropical Carbon Density Benchmarks)",
    "He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR 2016, 770–778. (Residual Learning Foundations)",
    "Buslaev, A., et al. (2020). Albumentations: Fast and flexible image augmentations. Information, 11(2), 125. (Data Augmentation Library)",
    "Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. NeurIPS 2019, 8026–8037. (Deep Learning Framework)",
]

for ref in refs:
    p = doc.add_paragraph()
    r = p.add_run(ref)
    r.font.name = 'Times New Roman'
    r.font.size = Pt(11)
    p.paragraph_format.space_after = Pt(8)

# ── SAVE ─────────────────────────────────────────────────────────
output_path = r"c:\Users\priya\OneDrive\Desktop\CV\PROJECT_REPORT.docx"
doc.save(output_path)
print(f"Report saved to: {output_path}")
print(f"Total sections: 16")
