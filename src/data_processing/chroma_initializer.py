"""
ChromaDB 初始化器
負責創建和管理 ChromaDB 客戶端和 collections
"""
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import logging
import os
import sys

# 將 src 目錄加入 Python 路徑
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rag.config import RAGConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ChromaDBInitializer:
    """ChromaDB 初始化器"""

    def __init__(self, config=None):
        """
        初始化

        Args:
            config: RAGConfig 實例，如果為 None 則使用預設配置
        """
        self.config = config or RAGConfig()
        self.client = None
        self.embedding_model = None
        self.collections = {}

    def initialize(self):
        """初始化 ChromaDB 客戶端和 collections"""
        logger.info("開始初始化 ChromaDB...")

        # 1. 創建客戶端
        self._create_client()

        # 2. 載入 Embedding 模型
        self._load_embedding_model()

        # 3. 創建或獲取 collections
        self._create_collections()

        logger.info("ChromaDB 初始化完成")

    def _create_client(self):
        """創建 ChromaDB 客戶端"""
        db_path = self.config.get_chroma_db_path()

        # 確保目錄存在
        os.makedirs(db_path, exist_ok=True)

        logger.info(f"創建 ChromaDB 客戶端，路徑：{db_path}")

        self.client = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(
                anonymized_telemetry=self.config.chroma_settings['anonymized_telemetry'],
                allow_reset=self.config.chroma_settings['allow_reset']
            )
        )

    def _load_embedding_model(self):
        """載入 Embedding 模型"""
        logger.info(f"載入 Embedding 模型：{self.config.embedding_model_name}")

        self.embedding_model = SentenceTransformer(
            self.config.embedding_model_name
        )

        logger.info(f"模型維度：{self.config.embedding_dimension}")

    def _create_collections(self):
        """創建所有 collections"""
        logger.info("創建 ChromaDB collections...")

        # Collection 1: 面試題目
        self.collections['questions'] = self.client.get_or_create_collection(
            name=self.config.get_collection_name('questions'),
            metadata={
                "description": self.config.collection_descriptions['questions'],
                "type": "fine_grained"
            }
        )
        logger.info(f"✓ Collection '{self.config.get_collection_name('questions')}' 已創建/載入")

        # Collection 2: 職業技能
        self.collections['skills'] = self.client.get_or_create_collection(
            name=self.config.get_collection_name('skills'),
            metadata={
                "description": self.config.collection_descriptions['skills'],
                "type": "medium_grained"
            }
        )
        logger.info(f"✓ Collection '{self.config.get_collection_name('skills')}' 已創建/載入")

        # Collection 3: 職業描述
        self.collections['profiles'] = self.client.get_or_create_collection(
            name=self.config.get_collection_name('profiles'),
            metadata={
                "description": self.config.collection_descriptions['profiles'],
                "type": "coarse_grained"
            }
        )
        logger.info(f"✓ Collection '{self.config.get_collection_name('profiles')}' 已創建/載入")

    def get_client(self):
        """獲取 ChromaDB 客戶端"""
        return self.client

    def get_collections(self):
        """獲取所有 collections"""
        return self.collections

    def get_embedding_model(self):
        """獲取 Embedding 模型"""
        return self.embedding_model

    def reset_all(self):
        """
        重置所有 collections（謹慎使用！）
        這會刪除所有資料
        """
        logger.warning("警告：即將重置所有 collections！")

        for collection_type in ['questions', 'skills', 'profiles']:
            collection_name = self.config.get_collection_name(collection_type)
            try:
                self.client.delete_collection(collection_name)
                logger.info(f"已刪除 collection: {collection_name}")
            except Exception as e:
                logger.warning(f"無法刪除 collection {collection_name}: {e}")

        # 重新創建
        self._create_collections()
        logger.info("所有 collections 已重置")

    def get_collection_stats(self):
        """獲取各 collection 的統計資訊"""
        stats = {}

        for key, collection in self.collections.items():
            try:
                count = collection.count()
                stats[key] = {
                    'name': collection.name,
                    'count': count
                }
            except Exception as e:
                stats[key] = {
                    'name': collection.name,
                    'count': 0,
                    'error': str(e)
                }

        return stats


def main():
    """測試 ChromaDB 初始化"""
    print("=" * 60)
    print("測試 ChromaDB 初始化")
    print("=" * 60)

    initializer = ChromaDBInitializer()
    initializer.initialize()

    print("\n" + "=" * 60)
    print("Collections 統計資訊")
    print("=" * 60)

    stats = initializer.get_collection_stats()
    for key, info in stats.items():
        print(f"\n【{key}】")
        print(f"  名稱：{info['name']}")
        print(f"  文檔數量：{info['count']}")
        if 'error' in info:
            print(f"  錯誤：{info['error']}")

    print("\n" + "=" * 60)
    print("初始化測試完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
