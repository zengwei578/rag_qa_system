from config import logging
log=logging.setup_logging()
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from dashscope import TextEmbedding
from config import settings
conf=settings.Settings


class EmbebdingModle:
    _instance=None
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance=super(EmbebdingModle,cls).__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self):
        #初始化模型，先从本地加载模型，如果本地没有就从HuggingFaceEmbeddings中下载
        model_name=conf.EMBEDDING_MODEL_NAME

        local_model_path=conf.MODELS_DIR/model_name.replace("/","_")
        if local_model_path.exists():
            log.info(f"从本地加载模型{local_model_path}")
            model_path=str(local_model_path)
        else:
            log.info(f"下载嵌入模型{model_name}")
            model_path=model_name
        try:
            self.model = HuggingFaceEmbeddings(
                model_name=model_path,
                model_kwargs={"device": settings.EMBEDDING_DEVICE},
                encode_kwargs={
                    "normalize_embeddings": True,
                    "batch_size": 32,
                }
            )
            log.info(f"嵌入模型已初始化: {model_name}")
        except Exception as e:
            log.error(f"初始化嵌入模型失败: {e}")
            raise
    def get_model(self):
        return self.model

def get_embedding_model():
    return EmbebdingModle().get_model()