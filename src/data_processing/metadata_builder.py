"""
Metadata 構建器
為不同類型的 chunks 構建 metadata
"""
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MetadataBuilder:
    """Metadata 構建器"""

    def build_question_metadata(self, career_info, question, question_index):
        """
        為面試題目 chunk 構建 metadata

        Args:
            career_info: 職業資料
            question: 問題文本
            question_index: 問題索引

        Returns:
            Dict: metadata
        """
        metadata = {
            "職業名稱": career_info.get('職業名稱', ''),
            "科系名稱": career_info.get('科系名稱', ''),
            "學院名稱": career_info.get('學院名稱', ''),
            "題目索引": question_index,
            "題目類型": self._infer_question_type(question),
            "chunk_type": "interview_question"
        }

        return metadata

    def build_skill_metadata(self, career_info, skills, group_index):
        """
        為技能組 chunk 構建 metadata

        Args:
            career_info: 職業資料
            skills: 技能列表
            group_index: 技能組索引

        Returns:
            Dict: metadata
        """
        metadata = {
            "職業名稱": career_info.get('職業名稱', ''),
            "科系名稱": career_info.get('科系名稱', ''),
            "學院名稱": career_info.get('學院名稱', ''),
            "技能列表": json.dumps(skills, ensure_ascii=False),  # JSON 格式存儲
            "技能數量": len(skills),
            "組別索引": group_index,
            "技能分類": self._classify_skills(skills),
            "chunk_type": "skill_group"
        }

        return metadata

    def build_profile_metadata(self, career_info):
        """
        為職業描述 chunk 構建 metadata

        Args:
            career_info: 職業資料

        Returns:
            Dict: metadata
        """
        metadata = {
            "職業名稱": career_info.get('職業名稱', ''),
            "科系名稱": career_info.get('科系名稱', ''),
            "學院名稱": career_info.get('學院名稱', ''),
            "學校名稱": career_info.get('學校名稱', ''),
            "技能總數": len(career_info.get('相關技能', [])),
            "題目總數": len(career_info.get('面試題目', [])),
            "chunk_type": "career_profile"
        }

        return metadata

    def _infer_question_type(self, question):
        """
        推斷問題類型

        Args:
            question: 問題文本

        Returns:
            str: 問題類型（經驗類/技能類/情境類/行為類）
        """
        # 簡單的關鍵詞匹配
        if any(keyword in question for keyword in ['經驗', '曾經', '過去', '之前', '專案', '實務']):
            return "經驗類"
        elif any(keyword in question for keyword in ['如何', '怎麼', '方法', '處理', '應對']):
            return "情境類"
        elif any(keyword in question for keyword in ['技能', '能力', '專長', '工具', '軟體']):
            return "技能類"
        elif any(keyword in question for keyword in ['描述', '說明', '舉例', '分享']):
            return "行為類"
        else:
            return "一般類"

    def _classify_skills(self, skills):
        """
        分類技能

        Args:
            skills: 技能列表

        Returns:
            str: 技能分類（核心技能/專業技能/軟技能）
        """
        # 簡單的分類邏輯
        technical_keywords = ['程式', '工程', '設計', '開發', '分析', '測試', '系統', '資料庫']
        soft_skills = ['溝通', '協調', '領導', '團隊', '問題解決', '時間管理', '創新']

        skills_text = ''.join(skills)

        if any(keyword in skills_text for keyword in technical_keywords):
            return "專業技能"
        elif any(keyword in skills_text for keyword in soft_skills):
            return "軟技能"
        else:
            return "核心技能"


def main():
    """測試 Metadata 構建器"""
    print("=" * 60)
    print("測試 Metadata 構建器")
    print("=" * 60)

    builder = MetadataBuilder()

    # 測試資料
    test_career = {
        "學校名稱": "國立宜蘭大學",
        "學院名稱": "人文及管理學院",
        "科系名稱": "應用經濟與管理學系",
        "職業名稱": "行政人員",
        "面試題目": [
            "請描述您曾經處理過的最複雜的行政任務。",
            "如何管理多項同時進行的工作？"
        ],
        "相關技能": ["文書處理", "檔案管理", "溝通協調"]
    }

    # 測試問題 metadata
    print("\n【面試題目 Metadata】")
    question_meta = builder.build_question_metadata(
        test_career,
        test_career['面試題目'][0],
        0
    )
    for key, value in question_meta.items():
        print(f"  {key}: {value}")

    # 測試技能 metadata
    print("\n【技能組 Metadata】")
    skill_meta = builder.build_skill_metadata(
        test_career,
        test_career['相關技能'],
        0
    )
    for key, value in skill_meta.items():
        print(f"  {key}: {value}")

    # 測試職業 metadata
    print("\n【職業描述 Metadata】")
    profile_meta = builder.build_profile_metadata(test_career)
    for key, value in profile_meta.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
