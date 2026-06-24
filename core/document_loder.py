from pathlib import Path
from config import logging
log=logging.setup_logging()
from langchain_community.document_loaders import (
PyMuPDFLoader,
TextLoader,
Docx2txtLoader,
UnstructuredMarkdownLoader,
UnstructuredExcelLoader
)
from config import settings
config=settings.Settings()
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentLoder:
    """统一文档加载器类"""
    # 支持的文档扩展名映射
    LOADER_MAP = {
        ".pdf": PyMuPDFLoader,
        ".docx": Docx2txtLoader,
        ".doc": Docx2txtLoader,
        ".txt": TextLoader,
        ".md": UnstructuredMarkdownLoader,
        ".xlsx": UnstructuredExcelLoader,
        ".xls": UnstructuredExcelLoader
    }

    def __init__(self, chunk_size:int =config.CHUNK_SIZE,chunk_overlap:int =config.CHUNK_OVERLAP):
        self.chunk_size=chunk_size
        self.chunk_overlap=chunk_overlap

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
            length_function=len
        )
    def load_file(self, file_path: str,metadata :dict=None):
        path=Path(file_path)
        if not path.exists():
            log.error("文件不存在")
            return []
        if not path.is_file():
            log.error("当前路径无文件")
            return []
        try:
            type=path.suffix.lower()
            if type not in self.LOADER_MAP:
                log.error(f"暂时不支持的文件类型：{type}")
                return []
            loader_class = self.LOADER_MAP[type]
            if type==".txt":
              loader=TextLoader(str(path),encoding="utf-8")
            else:
              loader=loader_class(str(path))
            documents=loader.load()

            log.info(f"成功加载文档：{documents},文档片段为：{len(documents)}")
            base_metadata={
                "source": str(path),
                "file_name":path.name,
                "file_type": type[1:]
            }
            if metadata:
                base_metadata.update(metadata)
            for doc in documents:
                doc.metadata.update(base_metadata)
            doc_list=self.text_splitter.split_documents(documents)
            log.info(f"文档分割成功{path},分割后的文档数为{len(doc_list)}")
            return doc_list
        except Exception as e:
            log.error(f"文件加载失败{e}")
            return []

    def load_files(self, file_dir: str,recursive: bool = True):
        path_dir=Path(file_dir)
        if not path_dir.exists():
            log.error(f"目录不存在: {path_dir}")
            return []
        all_docs=[]

        patten = "**/*" if recursive else "*"
        for file_path in path_dir.rglob(patten):
            if file_path.is_file() and file_path.suffix.lower() in self.LOADER_MAP:
                docs = self.load_file(str(file_path))
                all_docs.extend(docs)
        log.info(f"成功加载目录: {path_dir}, 共 {len(all_docs)} 个文档片段")
        return all_docs





if __name__ == '__main__':
    DocumentLoder().load_files("D:\\PyProject\\rag_qa_system\\data")