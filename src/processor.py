import os
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def load_image_with_easyocr(file_path):
    """Uses EasyOCR to extract text from image files."""
    try:
        import requests

        url = "https://api.ocr.space/parse/image"

        payload = {
            "apikey": "K81550269588957",
            "language": "eng",
            "OCREngine": "2",      # better accuracy
            "scale": "true",       # improves blur handling
            "isOverlayRequired": "false"
        }

        with open(file_path, "rb") as f:
            response = requests.post(url, data=payload, files={"file": f})

        data = response.json()

        # Debug (optional - can remove later)
        if data.get("IsErroredOnProcessing"):
            print(f"OCR.space error on {file_path}: {data.get('ErrorMessage')}")
            return []

        parsed_results = data.get("ParsedResults", [])

        if not parsed_results:
            print(f"No parsed results for {file_path}")
            return []

        text = parsed_results[0].get("ParsedText", "").strip()

        if not text:
            print(f"No text found in {file_path}")
            return []

        return [Document(page_content=text, metadata={"source": file_path})]

    except Exception as e:
        print(f"OCR.space error on {file_path}: {e}")
        return []

def load_file(file_path):
    """Loads a document based on its extension."""
    ext = os.path.splitext(file_path)[1].lower()
    
    try:
        if ext == '.pdf':
            loader = PyPDFLoader(file_path)
            return loader.load()
        elif ext in ['.docx', '.doc']:
            loader = Docx2txtLoader(file_path)
            return loader.load()
        elif ext in ['.png', '.jpg', '.jpeg']:
            return load_image_with_easyocr(file_path)
        else:
            print(f"Unsupported file type: {ext}")
            return []
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return []

def get_text_splitter():
    """Returns the text splitter to be used for chunking."""
    return RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        length_function=len
    )

def process_files(file_infos):
    """
    Processes a list of file info dicts: {'path': ..., 'drive_url': ..., 'name': ...}
    Loads documents, splits them into manageable chunks, and returns the list of chunked documents.
    """
    all_chunks = []
    text_splitter = get_text_splitter()
    
    for info in file_infos:
        path = info.get('path')
        drive_url = info.get('drive_url')
        
        if not path or not os.path.exists(path):
            print(f"File not found: {path}")
            continue
            
        docs = load_file(path)
        if docs:
            chunks = text_splitter.split_documents(docs)
            for chunk in chunks:
                # Store source info in metadata
                chunk.metadata['source_file'] = os.path.basename(path)
                if drive_url:
                    chunk.metadata['drive_url'] = drive_url
            all_chunks.extend(chunks)
            print(f"Processed {os.path.basename(path)} into {len(chunks)} chunks.")
            
    return all_chunks
