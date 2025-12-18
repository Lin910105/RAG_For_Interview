"""
RAG 核心檢索器
提供統一的檢索接口，支援四個應用場景
"""
import logging
from typing import List, Dict, Optional
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGRetriever:
    """RAG 檢索器 - 統一的檢索接口"""

    def __init__(self, chroma_client, collections, config=None):
        """
        初始化

        Args:
            chroma_client: ChromaDB 客戶端
            collections: Collections 字典 {'questions': ..., 'skills': ..., 'profiles': ...}
            config: RAGConfig 實例
        """
        self.client = chroma_client
        self.collections = collections
        self.config = config

    # ====================
    # 場景 1: 生成面試問題
    # ====================
    def retrieve_interview_questions(
        self,
        query: str,
        career_name: Optional[str] = None,
        top_k: int = 10,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """
        從題庫中檢索最相關的面試題目

        Args:
            query: 查詢文本（通常是履歷內容）
            career_name: 職業名稱（可選，用於過濾）
            top_k: 返回結果數量
            filters: 額外過濾條件

        Returns:
            List[Dict]: 檢索結果列表，每個結果包含 id, content, metadata, similarity
        """
        logger.info(f"檢索面試題目：query={query[:50]}..., career={career_name}, top_k={top_k}")

        # 構建過濾條件
        where_filter = filters or {}
        if career_name:
            where_filter['職業名稱'] = career_name

        try:
            # 執行檢索
            results = self.collections['questions'].query(
                query_texts=[query],
                n_results=top_k,
                where=where_filter if where_filter else None
            )

            # 格式化結果
            formatted = self._format_results(results)

            logger.info(f"✓ 檢索到 {len(formatted)} 個面試題目")
            return formatted

        except Exception as e:
            logger.error(f"✗ 檢索失敗：{e}")
            return []

    # ====================
    # 場景 2: 職位推薦
    # ====================
    def retrieve_career_recommendations(
        self,
        resume_text: str,
        top_k: int = 5,
        include_skills: bool = True
    ) -> List[Dict]:
        """
        根據履歷檢索推薦職業

        Args:
            resume_text: 履歷內容
            top_k: 返回職業數量
            include_skills: 是否包含詳細技能

        Returns:
            List[Dict]: 推薦職業列表
        """
        logger.info(f"檢索職業推薦：resume={resume_text[:50]}..., top_k={top_k}")

        try:
            # 1. 從 profiles 檢索相關職業
            career_results = self.collections['profiles'].query(
                query_texts=[resume_text],
                n_results=top_k
            )

            formatted_careers = self._format_results(career_results)

            # 2. 如果需要詳細技能，進一步檢索 skills collection
            if include_skills and formatted_careers:
                career_names = [r['metadata']['職業名稱'] for r in formatted_careers]

                # 檢索相關技能
                skill_results = self.collections['skills'].query(
                    query_texts=[resume_text],
                    n_results=top_k * 2,
                    where={"職業名稱": {"$in": career_names}}
                )

                # 合併技能到職業
                formatted_careers = self._merge_career_skills(
                    formatted_careers,
                    self._format_results(skill_results)
                )

            logger.info(f"✓ 檢索到 {len(formatted_careers)} 個推薦職業")
            return formatted_careers

        except Exception as e:
            logger.error(f"✗ 檢索失敗：{e}")
            return []

    # ====================
    # 場景 3: 履歷分析（職業路徑）
    # ====================
    def retrieve_career_paths(
        self,
        career_name: str,
        background: Optional[str] = None,
        top_k: int = 3
    ) -> List[Dict]:
        """
        檢索相關職業路徑

        Args:
            career_name: 目標職業
            background: 背景描述（學歷、經驗等）
            top_k: 返回結果數量

        Returns:
            List[Dict]: 相關職業路徑資訊
        """
        logger.info(f"檢索職業路徑：career={career_name}, background={background}")

        # 構建查詢
        query = f"{career_name} {background}" if background else career_name

        try:
            results = self.collections['profiles'].query(
                query_texts=[query],
                n_results=top_k
            )

            formatted = self._format_results(results)

            logger.info(f"✓ 檢索到 {len(formatted)} 個職業路徑")
            return formatted

        except Exception as e:
            logger.error(f"✗ 檢索失敗：{e}")
            return []

    # ====================
    # 場景 4: 回答評估（標準答案範例）
    # ====================
    def retrieve_answer_examples(
        self,
        question: str,
        career_name: str,
        top_k: int = 3
    ) -> List[Dict]:
        """
        檢索標準答案範例（未來擴展功能）

        Args:
            question: 面試問題
            career_name: 職業名稱
            top_k: 返回結果數量

        Returns:
            List[Dict]: 標準答案範例（目前返回相似問題）
        """
        logger.info(f"檢索答案範例：question={question[:50]}..., career={career_name}")

        # 目前返回相似問題作為參考
        # 未來可以建立專門的答案範例 collection
        return self.retrieve_interview_questions(
            query=question,
            career_name=career_name,
            top_k=top_k
        )

    # ====================
    # 通用檢索方法
    # ====================
    def search(
        self,
        query: str,
        collection_name: str,
        top_k: int = 10,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """
        通用檢索方法

        Args:
            query: 查詢文本
            collection_name: collection 類型 ('questions', 'skills', 'profiles')
            top_k: 返回結果數量
            filters: metadata 過濾條件

        Returns:
            List[Dict]: 檢索結果
        """
        if collection_name not in self.collections:
            logger.error(f"無效的 collection: {collection_name}")
            return []

        try:
            results = self.collections[collection_name].query(
                query_texts=[query],
                n_results=top_k,
                where=filters if filters else None
            )

            return self._format_results(results)

        except Exception as e:
            logger.error(f"檢索失敗：{e}")
            return []

    # ====================
    # 輔助方法
    # ====================
    def _format_results(self, raw_results):
        """
        格式化 ChromaDB 原始結果

        Args:
            raw_results: ChromaDB query 返回的原始結果

        Returns:
            List[Dict]: 格式化後的結果列表
        """
        formatted = []

        if not raw_results or not raw_results.get('ids'):
            return formatted

        # ChromaDB 返回的結果是嵌套列表
        ids = raw_results['ids'][0] if raw_results['ids'] else []
        documents = raw_results['documents'][0] if raw_results['documents'] else []
        metadatas = raw_results['metadatas'][0] if raw_results['metadatas'] else []
        distances = raw_results['distances'][0] if raw_results['distances'] else []

        for i in range(len(ids)):
            formatted.append({
                'id': ids[i],
                'content': documents[i] if i < len(documents) else '',
                'metadata': metadatas[i] if i < len(metadatas) else {},
                'distance': distances[i] if i < len(distances) else 1.0,
                'similarity': 1 - (distances[i] if i < len(distances) else 1.0)  # 轉換為相似度
            })

        return formatted

    def _merge_career_skills(self, career_results, skill_results):
        """
        合併職業和技能檢索結果

        Args:
            career_results: 職業檢索結果
            skill_results: 技能檢索結果

        Returns:
            List[Dict]: 合併後的結果
        """
        # 為每個職業添加技能資訊
        for career in career_results:
            career_name = career['metadata']['職業名稱']

            # 找到屬於該職業的技能
            career_skills = []
            for skill in skill_results:
                if skill['metadata'].get('職業名稱') == career_name:
                    # 解析技能列表（從 JSON 字串）
                    skill_list = skill['metadata'].get('技能列表', '[]')
                    try:
                        parsed_skills = json.loads(skill_list)
                        career_skills.extend(parsed_skills)
                    except:
                        pass

            # 添加到職業資訊中
            career['skills'] = list(set(career_skills))  # 去重

        return career_results

    def get_stats(self):
        """獲取各 collection 的統計資訊"""
        stats = {}
        for key, collection in self.collections.items():
            try:
                stats[key] = {
                    'name': collection.name,
                    'count': collection.count()
                }
            except Exception as e:
                stats[key] = {
                    'name': key,
                    'count': 0,
                    'error': str(e)
                }
        return stats


def main():
    """測試 RAG 檢索器"""
    print("=" * 70)
    print("測試 RAG 檢索器")
    print("=" * 70)

    # 這個測試需要先運行 import_data_to_chroma.py 導入資料
    from data_processing.chroma_initializer import ChromaDBInitializer

    # 初始化
    initializer = ChromaDBInitializer()
    initializer.initialize()

    # 創建檢索器
    retriever = RAGRetriever(
        chroma_client=initializer.get_client(),
        collections=initializer.get_collections()
    )

    # 顯示統計
    print("\n【Collection 統計】")
    stats = retriever.get_stats()
    for key, info in stats.items():
        print(f"  {key}: {info['count']} documents")

    # 測試 1: 檢索面試題目
    print("\n" + "=" * 70)
    print("測試 1: 檢索面試題目")
    print("=" * 70)

    test_query = "我有 Python 和資料分析的經驗"
    results = retriever.retrieve_interview_questions(
        query=test_query,
        top_k=5
    )

    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result['content'][:80]}...")
        print(f"   職業：{result['metadata'].get('職業名稱', 'N/A')}")
        print(f"   相似度：{result['similarity']:.2%}")

    # 測試 2: 職業推薦
    print("\n" + "=" * 70)
    print("測試 2: 職業推薦")
    print("=" * 70)

    resume_text = "資訊工程系畢業，具備 Python、機器學習、資料分析能力"
    results = retriever.retrieve_career_recommendations(
        resume_text=resume_text,
        top_k=3,
        include_skills=True
    )

    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result['metadata'].get('職業名稱', 'N/A')}")
        print(f"   科系：{result['metadata'].get('科系名稱', 'N/A')}")
        print(f"   相似度：{result['similarity']:.2%}")
        if 'skills' in result:
            print(f"   匹配技能：{', '.join(result['skills'][:5])}")


if __name__ == "__main__":
    main()
