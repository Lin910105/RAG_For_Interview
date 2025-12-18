"""
RAG 系統配置
"""
import os


class RAGConfig:
    """RAG 系統配置類"""

    def __init__(self):
        # ChromaDB 配置
        self.chroma_db_path = os.path.join(os.path.dirname(__file__), "..", "..", "chroma_db")
        self.chroma_settings = {
            "anonymized_telemetry": False,
            "allow_reset": True
        }

        # Embedding 模型配置
        self.embedding_model_name = "paraphrase-multilingual-MiniLM-L12-v2"
        self.embedding_dimension = 384

        # Collection 名稱
        self.collection_names = {
            'questions': 'interview_questions',
            'skills': 'career_skills',
            'profiles': 'career_profiles'
        }

        # Collection 描述
        self.collection_descriptions = {
            'questions': '面試題目知識庫 - 細粒度檢索',
            'skills': '職業技能知識庫 - 中粒度檢索',
            'profiles': '職業整體描述 - 粗粒度檢索（fallback）'
        }

        # 檢索參數
        self.default_top_k = 10
        self.similarity_threshold = 0.5  # 相似度閾值
        self.max_context_tokens = 1500  # LLM context 最大 tokens

        # Chunking 參數
        self.skills_per_group = 3  # 每組技能數量

        # 批次處理參數
        self.batch_size = 100  # 資料導入的批次大小

    def get_chroma_db_path(self):
        """獲取 ChromaDB 資料庫路徑"""
        return self.chroma_db_path

    def get_collection_name(self, collection_type):
        """
        獲取 collection 名稱

        Args:
            collection_type: 'questions', 'skills', 或 'profiles'

        Returns:
            str: Collection 名稱
        """
        return self.collection_names.get(collection_type, '')

    def get_all_collection_names(self):
        """獲取所有 collection 名稱"""
        return list(self.collection_names.values())
