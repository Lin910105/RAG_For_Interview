"""
查詢構建器
根據不同場景優化查詢文本
"""
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QueryBuilder:
    """查詢構建器"""

    @staticmethod
    def build_interview_query(resume_text: str, career_name: str) -> str:
        """
        構建面試問題檢索查詢

        Args:
            resume_text: 履歷內容
            career_name: 職業名稱

        Returns:
            str: 優化後的查詢文本
        """
        # 組合職業名稱和履歷片段
        # 優先使用履歷的前 500 字元（通常包含最重要的資訊）
        query = f"{career_name} {resume_text[:500]}"

        return query

    @staticmethod
    def build_career_query(resume_text: str) -> str:
        """
        構建職業推薦檢索查詢

        Args:
            resume_text: 履歷內容

        Returns:
            str: 優化後的查詢文本
        """
        # 對於職業推薦，使用履歷的前 800 字元
        # 包含更多背景資訊以提高匹配準確度
        return resume_text[:800]

    @staticmethod
    def build_skill_query(resume_text: str) -> str:
        """
        構建技能檢索查詢（從履歷中提取技能相關文本）

        Args:
            resume_text: 履歷內容

        Returns:
            str: 優化後的查詢文本
        """
        # 簡單版本：直接使用履歷文本
        # 進階版本：可以使用 LLM 提取技能關鍵字
        return resume_text[:600]

    @staticmethod
    def extract_key_info(text: str) -> dict:
        """
        從文本中提取關鍵資訊（簡化版本）

        Args:
            text: 文本內容

        Returns:
            dict: 提取的關鍵資訊
        """
        # 這是一個簡化版本
        # 實際使用中可以用 LLM 或 NER 模型來提取

        key_info = {
            'education': [],
            'skills': [],
            'experience': []
        }

        # 簡單的關鍵字匹配
        education_keywords = ['大學', '碩士', '博士', '學士', '碩士', '科系', '學院']
        skill_keywords = ['技能', '能力', '專長', '擅長', '熟悉']
        experience_keywords = ['經驗', '工作', '實習', '專案', '研究']

        lines = text.split('\n')
        for line in lines:
            if any(kw in line for kw in education_keywords):
                key_info['education'].append(line.strip())
            elif any(kw in line for kw in skill_keywords):
                key_info['skills'].append(line.strip())
            elif any(kw in line for kw in experience_keywords):
                key_info['experience'].append(line.strip())

        return key_info


def main():
    """測試查詢構建器"""
    print("=" * 60)
    print("測試查詢構建器")
    print("=" * 60)

    # 測試履歷文本
    test_resume = """
    姓名：王小明
    學歷：國立宜蘭大學 資訊工程學系 碩士
    技能：Python, TensorFlow, PyTorch, 資料分析, 機器學習
    經驗：
    - AI 研究助理（2年）
    - 開發過影像辨識系統
    - 熟悉深度學習模型訓練
    專案：
    - 人臉辨識系統
    - 自然語言處理專案
    """

    builder = QueryBuilder()

    # 測試面試查詢
    print("\n【面試問題查詢】")
    query1 = builder.build_interview_query(test_resume, "資料分析師")
    print(f"查詢文本：{query1[:100]}...")

    # 測試職業查詢
    print("\n【職業推薦查詢】")
    query2 = builder.build_career_query(test_resume)
    print(f"查詢文本：{query2[:100]}...")

    # 測試關鍵資訊提取
    print("\n【關鍵資訊提取】")
    key_info = builder.extract_key_info(test_resume)
    print(f"學歷：{key_info['education']}")
    print(f"技能：{key_info['skills']}")
    print(f"經驗：{key_info['experience']}")


if __name__ == "__main__":
    main()
