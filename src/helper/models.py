from sentence_transformers import SentenceTransformer, CrossEncoder
from dotenv import load_dotenv
import os

load_dotenv(".env")

class Models:

    @staticmethod
    def get_encoder():

        encoder_name = "sentence-transformers/all-MiniLM-L6-v2"
        
        return SentenceTransformer(model_name_or_path = encoder_name, token = os.getenv("HF_TOKEN", None))

    @staticmethod
    def get_localreranker():
        
        reranker_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"

        return CrossEncoder(reranker_name, token = os.getenv("HF_TOKEN", None))

    @staticmethod
    def get_localencoder():

        encoder_path = "models\\local-all-MiniLM-L6-v2"
        return SentenceTransformer(encoder_path, local_files_only = True)

    @staticmethod
    def get_localreranker():
    
        reranker_path = "models\\local-ms-marco-MiniLM-L-6-v2"
        return CrossEncoder(reranker_path, local_files_only = True)