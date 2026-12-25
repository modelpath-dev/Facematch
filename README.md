# Facematch

Compare faces in photos, PDF pages and images embedded in Excel workbooks. Facematch uses DeepFace to compare each role's reference documents with its comparison files.

[Start with a small issue](https://github.com/modelpath-dev/Facematch/issues?q=is%3Aissue%20is%3Aopen%20no%3Aassignee%20label%3A%22good%20first%20issue%22) or [run the folder tests](CONTRIBUTING.md) without a model or photos.

Use only documents you are authorized to process. Keep inputs, extracted images and reports private. The similarity score is a model estimate and does not establish identity.

## Technologies Used

### Core Libraries

- **DeepFace**: For face detection, embedding extraction, and face verification
- **OpenCV**: For image processing and manipulation
- **TensorFlow/Keras**: Backend for deep learning models
- **ArcFace Model**: State-of-the-art face recognition model for generating embeddings
- **RetinaFace**: High-performance face detection backend

### Document Processing

- **pdf2image**: Converts PDF documents to images for face extraction
- **openpyxl**: Extracts images from Excel (.xlsx) files
- **mimetypes**: Identifies file types for appropriate processing

### Infrastructure & Utilities

- **boto3**: AWS SDK for cloud storage integration
- **python-dotenv**: Environment variable management
- **pandas**: Data processing and manipulation

## System Architecture

The system follows a modular architecture with the following components:

1. **Input Handlers**: Process different input formats (JSON configuration or folder scanning)
2. **Document Processor**: Extracts images from various document types (PDF, Excel, images)
3. **Face Engine**: Detects faces, generates embeddings, and performs verification
4. **Core Engine**: Orchestrates the entire verification pipeline

### Key Features

- Multi-format document support (images, PDFs, Excel files)
- Automatic face detection with quality filtering
- Image rotation handling for improved face detection
- Configurable verification thresholds
- Detailed result reporting with confidence scores

## Setup Instructions

### Prerequisites

- Python 3.11 for the contributor tests
- pip package manager
- Poppler for PDF conversion with `pdf2image`

### Installation Steps

1. Clone the repository:

   ```bash
   git clone https://github.com/modelpath-dev/Facematch.git
   cd Facematch
   ```
2. Install required packages:

   ```bash
   pip install -r requirements.txt
   ```
3. For JSON mode, configure AWS credentials for read access to the S3 objects. Folder mode uses local documents. Keep credentials outside version control.

### Running the System

#### Mode 1: JSON Input

Process applicants defined in a JSON configuration file:

```bash
python main.py --mode json --input path/to/input.json --output path/to/output.json
```

#### Mode 2: Folder Input

Each role has a `primary` folder for reference documents and a `compare_with` folder for files to check. A local input directory might look like this.

```text
documents/
  applicant/
    primary/id.pdf
    compare_with/photo.jpg
  co-applicant/
    primary/record.xlsx
    compare_with/photo.png
```

```bash
python main.py --mode folder --input documents --output output.json
```

### JSON Input Format

JSON mode downloads S3 objects into a `dataset` directory beside the input file. Replace the example paths with your own. The `comparison_matrix` maps each role to the document classes to compare.

```json
{
  "comparison_matrix": [
    {"role": "Applicant", "primary": "id", "compare_with": ["selfie"]}
  ],
  "applicants": [
    {
      "key": "applicant",
      "documents": [
        {
          "file_path": "s3://example-bucket/id_document.jpg",
          "document_class": "id",
          "original_filename": "id_document.jpg"
        },
        {
          "file_path": "s3://example-bucket/selfie.jpg",
          "document_class": "selfie",
          "original_filename": "selfie.jpg"
        }
      ]
    }
  ]
}
```

## How It Works

1. **Document Extraction**: The system identifies document types and extracts images appropriately:

   - Image files: Direct processing
   - PDF files: Conversion to high-resolution images
   - Excel files: Extraction of embedded images
2. **Face Detection**: Using RetinaFace, the system detects faces in extracted images with quality filtering:

   - Confidence thresholding
   - Size validation
   - Area ratio checks
3. **Rotation Handling**: Automatically rotates images to find optimal face detection angles.
4. **Embedding Generation**: ArcFace model generates robust facial embeddings for detected faces.
5. **Verification**: Compares embeddings using cosine similarity with configurable thresholds.
6. **Result Generation**: Produces detailed comparison results with confidence scores and metadata.

## Configuration Options

Key parameters can be adjusted in the FaceAnalyzer class:

- `min_face_confidence`: Minimum confidence for face detection (default: 0.5)
- `match_threshold`: Threshold for face matching (default: 0.60)
- `min_face_size`: Minimum face dimension in pixels (default: 30)
- `enable_rotation`: Whether to try multiple rotations (default: True)

## Output Format

The system generates a JSON output with the following structure:

```json
{
  "status": "success",
  "applicant": {
    "role": "applicant",
    "primary_faces_detected": 1,
    "comparisons": [
      {
        "document_class": "selfie",
        "filename": "selfie.jpg",
        "faces_found": 1,
        "is_match": true,
        "confidence": 0.9234,
        "distance": 0.0766,
        "rotation_angle": 0,
        "details": "Comparison complete"
      }
    ]
  },
  "co_applicants": []
}
```

## Troubleshooting

Common issues and solutions:

1. **No faces detected**: Ensure images are clear and faces are well-lit
2. **Low confidence scores**: Check image quality and resolution
3. **Installation errors**: Make sure all dependencies are installed correctly
4. **Memory issues**: Process smaller batches of documents
