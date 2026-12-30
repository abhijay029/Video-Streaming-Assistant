from sentence_transformers import SentenceTransformer, CrossEncoder
from dotenv import load_dotenv
import os
from pathlib import Path

load_dotenv(".env")

BASE_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = BASE_DIR / "models"

class Models:

    @staticmethod
    def get_encoder():

        encoder_name = "sentence-transformers/all-MiniLM-L6-v2"
        
        return SentenceTransformer(model_name_or_path = encoder_name, token = os.getenv("HF_TOKEN", None))

    @staticmethod
    def get_reranker():
        
        reranker_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"

        return CrossEncoder(reranker_name, token = os.getenv("HF_TOKEN", None))

    @staticmethod
    def get_localencoder():

        encoder_path = MODELS_DIR / "local-all-MiniLM-L6-v2"
        return SentenceTransformer(encoder_path, local_files_only = True)

    @staticmethod
    def get_localreranker():
    
        reranker_path = MODELS_DIR / "local-ms-marco-MiniLM-L-6-v2"
        return CrossEncoder(reranker_path, local_files_only = True)