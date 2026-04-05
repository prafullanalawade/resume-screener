from typing import List, Tuple
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_community.embeddings import FakeEmbeddings

class ResumeVectorStore:
    def __init__(self):
        """Initialize vector store with fake embeddings for RAG"""
        self.embeddings = FakeEmbeddings(size=768)
        self.vectorstore = None
    
    def create_index(self, documents: List[Document], save_path: str = "vectorstore"):
        """Create FAISS index for RAG retrieval"""
        try:
            self.vectorstore = FAISS.from_documents(documents, self.embeddings)
            self.vectorstore.save_local(save_path)
            return self.vectorstore
        except Exception as e:
            raise Exception(f"Error creating index: {str(e)}")
    
    def load_index(self, load_path: str = "vectorstore"):
        """Load existing FAISS index"""
        try:
            self.vectorstore = FAISS.load_local(
                load_path, 
                self.embeddings, 
                allow_dangerous_deserialization=True
            )
            return self.vectorstore
        except Exception as e:
            raise Exception(f"Error loading index: {str(e)}")
    
    def search_similar(self, query: str, k: int = 5) -> List[Tuple[Document, float]]:
        """RAG: Retrieve top-k most relevant resume chunks"""
        if not self.vectorstore:
            raise ValueError("Vector store not initialized")
        
        try:
            results = self.vectorstore.similarity_search_with_score(query, k=k)
            return results
        except Exception as e:
            raise Exception(f"Error searching: {str(e)}")
    
    def get_relevant_context(self, query: str, k: int = 3) -> str:
        """RAG: Get relevant context as string"""
        results = self.search_similar(query, k)
        context = "\n\n".join([doc.page_content for doc, score in results])
        return context