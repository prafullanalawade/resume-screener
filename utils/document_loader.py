import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def load_resume(file_path: str):
    """Load and extract text from resume files (PDF, DOCX, TXT)"""
    file_extension = os.path.splitext(file_path)[1].lower()
    
    try:
        if file_extension == '.pdf':
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            
        elif file_extension == '.docx':
            import docx2txt
            text = docx2txt.process(file_path)
            documents = [Document(page_content=text, metadata={"source": file_path})]
            
        elif file_extension == '.txt':
            loader = TextLoader(file_path, encoding='utf-8')
            documents = loader.load()
            
        else:
            raise ValueError(f"Unsupported file type: {file_extension}")
        
        if not documents:
            raise ValueError(f"No content extracted from {file_path}")
        
        # Split into chunks for RAG
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""],
            length_function=len
        )
        
        chunks = text_splitter.split_documents(documents)
        full_text = documents[0].page_content
        
        return chunks, full_text
        
    except Exception as e:
        raise Exception(f"Error loading {file_path}: {str(e)}")