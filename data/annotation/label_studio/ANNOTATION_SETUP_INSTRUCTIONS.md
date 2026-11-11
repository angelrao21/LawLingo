# LawLingo — Human Annotation Platform Setup Instructions

**Platform**: [Label Studio](https://labelstud.io/) (Community Open-Source / Local Deployment)  
**Target Tasks**:
1. Legal Named Entity Recognition (`LegalNER`) — 8 Classes
2. Rhetorical Role Classification (`Rhetorical Roles`) — 7 Classes (Strictly Single-Label)

---

## 1. Quick Start & Local Setup

Label Studio runs as a local web service on your machine or private network. No cloud accounts, external APIs, or data transfers are required.

### 1.1 Installation
Install Label Studio via `pip`:
```bash
pip install label-studio
```

### 1.2 Launching Label Studio
Start the local server with persistent data storage:
```bash
label-studio start --port 8080 --data-dir ./label_studio_data
```
Open your browser at `http://localhost:8080` and log in (or sign up locally).

---

## 2. Project Setup: LegalNER

### 2.1 Create Project
1. Click **Create Project**.
2. Name: `LawLingo_LegalNER_Gold_Review` (or `LawLingo_LegalNER_Train_Batch1`).
3. Description: `Legal Named Entity Recognition on Indian Supreme Court Judgments (2023-2025)`.

### 2.2 Configure Labeling Interface
1. Go to **Labeling Setup** $\to$ **Custom template**.
2. Paste the contents of [`data/annotation/label_studio/config/label_studio_ner_config.xml`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/label_studio/config/label_studio_ner_config.xml).
3. The interface will render 8 colored entity labels (`PERSON`, `ORGANIZATION`, `LOCATION`, `COURT`, `STATUTE`, `SECTION`, `CASE_CITATION`, `DATE`) and a Reviewer Notes text area.
4. Click **Save**.

### 2.3 Import Tasks
1. Go to **Data Manager** $\to$ **Import**.
2. Upload the appropriate task file:
   - For Gold Double Annotation (Annotator 1): `data/annotation/label_studio/ner/ner_gold_annotator_1_import.json`
   - For Gold Double Annotation (Annotator 2): `data/annotation/label_studio/ner/ner_gold_annotator_2_import.json`
   - For Training Queue: `data/annotation/label_studio/ner/ner_train_tasks_import.json`
3. Click **Import**. Pre-annotation suggestions (dates, courts, citations) will load as draft annotations.

---

## 3. Project Setup: Rhetorical Role Classification

### 3.1 Create Project
1. Click **Create Project**.
2. Name: `LawLingo_RhetoricalRoles_Gold_Review` (or `LawLingo_RhetoricalRoles_Train_Batch1`).
3. Description: `Single-Label Rhetorical Role Classification on Indian Supreme Court Judgments (2023-2025)`.

### 3.2 Configure Labeling Interface
1. Go to **Labeling Setup** $\to$ **Custom template**.
2. Paste the contents of [`data/annotation/label_studio/config/label_studio_rr_config.xml`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/label_studio/config/label_studio_rr_config.xml).
3. The interface enforces **single-choice selection** across the 7 canonical roles:
   `FACTS`, `ISSUES`, `ARGUMENTS`, `EVIDENCE`, `REASONING`, `DECISION`, `PROCEDURAL`.
4. Click **Save**.

### 3.3 Import Tasks
1. Go to **Data Manager** $\to$ **Import**.
2. Upload the appropriate task file:
   - For Gold Double Annotation (Annotator 1): `data/annotation/label_studio/rhetorical_roles/rr_gold_annotator_1_import.json`
   - For Gold Double Annotation (Annotator 2): `data/annotation/label_studio/rhetorical_roles/rr_gold_annotator_2_import.json`
   - For Training Queue: `data/annotation/label_studio/rhetorical_roles/rr_train_tasks_import.json`
3. Click **Import**.

---

## 4. Double Annotation & Independent Review Workflow

### 4.1 Independent Annotations
To establish a statistically valid gold evaluation benchmark:
1. Two legally trained annotators (`Annotator 1` and `Annotator 2`) must annotate the gold set **independently without consulting each other**.
2. In Label Studio:
   - **Option A (Separate Projects)**: Annotator 1 imports `*_gold_annotator_1_import.json` into Project 1. Annotator 2 imports `*_gold_annotator_2_import.json` into Project 2.
   - **Option B (Shared Multi-User Project)**: Under **Settings** $\to$ **General**, set `Minimum annotations per task = 2`. Both annotators log in with separate user accounts and submit annotations.

### 4.2 Guidelines Adherence
- Reviewers must follow [`data/annotation/ner/ANNOTATION_GUIDELINES.md`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/ner/ANNOTATION_GUIDELINES.md) and [`data/annotation/rhetorical_roles/ANNOTATION_GUIDELINES.md`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/rhetorical_roles/ANNOTATION_GUIDELINES.md).
- **Heuristic Suggestions**: Suggestions are draft hints only. Annotators must correct missing names/advocates (`PERSON`), organizations (`ORGANIZATION`), and locations (`LOCATION`).
- **Single-Label Discipline**: For Rhetorical Roles, select exactly one primary role representing the dominant communicative purpose of the paragraph.

---

## 5. Exporting, Agreement & Adjudication

### 5.1 Exporting from Label Studio
1. In the project Data Manager, click **Export**.
2. Select **JSON** (Complete export with tasks, annotations, and metadata).
3. Save the exported files, e.g.:
   - `ner_gold_ann1_export.json`
   - `ner_gold_ann2_export.json`
   - `rr_gold_ann1_export.json`
   - `rr_gold_ann2_export.json`

### 5.2 Measuring Inter-Annotator Agreement (IAA)
Run the automated agreement tool:
```bash
# Rhetorical Roles (Cohen's Kappa & Confusion Matrix)
python3 scripts/compute_inter_annotator_agreement.py \
  --task rr \
  --ann1 path/to/rr_gold_ann1_export.json \
  --ann2 path/to/rr_gold_ann2_export.json \
  --output data/reports/rr_gold_iaa_report.json

# LegalNER (Exact & Lenient Span F1 + Character Kappa)
python3 scripts/compute_inter_annotator_agreement.py \
  --task ner \
  --ann1 path/to/ner_gold_ann1_export.json \
  --ann2 path/to/ner_gold_ann2_export.json \
  --output data/reports/ner_gold_iaa_report.json
```

### 5.3 Automated Adjudication & Gold Export
Run the adjudication engine to auto-accept unanimous decisions and flag disputes:
```bash
# Rhetorical Roles
python3 scripts/adjudicate_annotations.py \
  --task rr \
  --ann1 path/to/rr_gold_ann1_export.json \
  --ann2 path/to/rr_gold_ann2_export.json \
  --resolutions data/annotation/adjudication_resolutions_rr.json \
  --output_gold data/annotation/rhetorical_roles/rr_gold_test_double_annotation.parquet \
  --output_verified data/annotation/verified/rr_verified_gold_test.parquet

# LegalNER
python3 scripts/adjudicate_annotations.py \
  --task ner \
  --ann1 path/to/ner_gold_ann1_export.json \
  --ann2 path/to/ner_gold_ann2_export.json \
  --resolutions data/annotation/adjudication_resolutions_ner.json \
  --output_gold data/annotation/ner/ner_gold_test_double_annotation.parquet \
  --output_verified data/annotation/verified/ner_verified_gold_test.parquet
```

### 5.4 Exporting Completed Training/Validation Tasks
To ingest reviewed training or validation splits:
```bash
python3 scripts/export_label_studio_annotations.py \
  --task ner \
  --input path/to/ner_train_completed_export.json \
  --output_parquet data/annotation/verified/ner_train_verified.parquet \
  --report data/reports/ner_train_export_validation_report.json

python3 scripts/export_label_studio_annotations.py \
  --task rr \
  --input path/to/rr_train_completed_export.json \
  --output_parquet data/annotation/verified/rr_train_verified.parquet \
  --report data/reports/rr_train_export_validation_report.json
```

