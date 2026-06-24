from config import logging
log=logging.setup_logging()
import shutil
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma, FAISS
from config.settings import settings
from core.embedding import get_embedding_model


