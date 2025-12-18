"""
Chunk 構建器
將職業資料切分成細粒度的 chunks
"""
import logging
import os
import sys

# 將 src 目錄加入 Python 路徑
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rag.config import RAGConfig
from data_processing.metadata_builder import MetadataBuilder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ChunkBuilder:
    """Chunk 構建器"""

    def __init__(self, config=None):
        """
        初始化

        Args:
            config: RAGConfig 實例
        """
        self.config = config or RAGConfig()
        self.metadata_builder = MetadataBuilder()

    def chunk_career_data(self, career_info):
        """
        將一個職業的資料切分成多個 chunks

        Args:
            career_info: 職業資料字典，包含：
                - 學院名稱
                - 科系名稱
                - 職業名稱
                - 面試題目（列表）
                - 相關技能（列表）

        Returns:
            List[Dict]: chunks 列表，每個 chunk 包含 id, type, content, metadata
        """
        chunks = []

        職業名稱 = career_info.get('職業名稱', '')
        科系名稱 = career_info.get('科系名稱', '')
        學院名稱 = career_info.get('學院名稱', '')
        面試題目 = career_info.get('面試題目', [])
        相關技能 = career_info.get('相關技能', [])

        # 1. 切分面試題目（每題一個 chunk）
        for idx, question in enumerate(面試題目):
            chunk_id = f"{職業名稱}_q_{idx}"
            chunk = {
                'id': chunk_id,
                'type': 'interview_question',
                'content': question,
                'metadata': self.metadata_builder.build_question_metadata(
                    career_info=career_info,
                    question=question,
                    question_index=idx
                )
            }
            chunks.append(chunk)

        logger.debug(f"[{職業名稱}] 切分 {len(面試題目)} 個面試題目 chunks")

        # 2. 切分技能（每 3-4 個技能一組）
        skills_per_group = self.config.skills_per_group

        for i in range(0, len(相關技能), skills_per_group):
            skill_group = 相關技能[i:i+skills_per_group]
            chunk_id = f"{職業名稱}_s_{i//skills_per_group}"

            # 生成技能組的內容文本
            content = self._create_skill_group_content(職業名稱, skill_group)

            chunk = {
                'id': chunk_id,
                'type': 'skill_group',
                'content': content,
                'metadata': self.metadata_builder.build_skill_metadata(
                    career_info=career_info,
                    skills=skill_group,
                    group_index=i//skills_per_group
                )
            }
            chunks.append(chunk)

        logger.debug(f"[{職業名稱}] 切分 {len(相關技能)//skills_per_group + 1} 個技能組 chunks")

        # 3. 職業整體描述（作為 fallback）
        profile_chunk = {
            'id': f"{職業名稱}_profile",
            'type': 'career_profile',
            'content': self._create_career_summary(career_info),
            'metadata': self.metadata_builder.build_profile_metadata(career_info)
        }
        chunks.append(profile_chunk)

        logger.debug(f"[{職業名稱}] 創建 1 個職業描述 chunk")

        logger.info(f"✓ [{職業名稱}] 總共切分 {len(chunks)} 個 chunks")

        return chunks

    def _create_skill_group_content(self, 職業名稱, skills):
        """
        為技能組生成描述文本

        Args:
            職業名稱: 職業名稱
            skills: 技能列表

        Returns:
            str: 技能組描述文本
        """
        skills_text = "、".join(skills)
        content = f"{職業名稱}需要以下技能：{skills_text}。"

        # 添加更多描述性文本，提高檢索效果
        content += f"這些技能對於{職業名稱}來說是重要的專業能力。"

        return content

    def _create_career_summary(self, career_info):
        """
        創建職業整體摘要

        Args:
            career_info: 職業資料

        Returns:
            str: 職業摘要文本
        """
        職業名稱 = career_info.get('職業名稱', '')
        科系名稱 = career_info.get('科系名稱', '')
        學院名稱 = career_info.get('學院名稱', '')
        相關技能 = career_info.get('相關技能', [])
        面試題目 = career_info.get('面試題目', [])

        # 構建摘要文本
        summary_parts = []

        # 基本資訊
        summary_parts.append(f"{職業名稱}隸屬於{學院名稱}的{科系名稱}。")

        # 技能摘要
        if 相關技能:
            skills_sample = 相關技能[:5]  # 取前 5 個技能
            skills_text = "、".join(skills_sample)
            summary_parts.append(f"該職位需要的核心技能包括：{skills_text}等。")

        # 面試題目數量
        if 面試題目:
            summary_parts.append(f"該職位有 {len(面試題目)} 個常見面試問題。")

        summary = " ".join(summary_parts)

        return summary

    def chunk_all_careers(self, career_data_list):
        """
        批次處理多個職業資料

        Args:
            career_data_list: 職業資料列表

        Returns:
            Dict: 分類後的 chunks，格式為 {
                'questions': [...],
                'skills': [...],
                'profiles': [...]
            }
        """
        all_chunks = {
            'questions': [],
            'skills': [],
            'profiles': []
        }

        logger.info(f"開始切分 {len(career_data_list)} 個職業資料...")

        for idx, career_info in enumerate(career_data_list, 1):
            職業名稱 = career_info.get('職業名稱', f'未知_{idx}')

            try:
                chunks = self.chunk_career_data(career_info)

                # 按類型分類
                for chunk in chunks:
                    if chunk['type'] == 'interview_question':
                        all_chunks['questions'].append(chunk)
                    elif chunk['type'] == 'skill_group':
                        all_chunks['skills'].append(chunk)
                    elif chunk['type'] == 'career_profile':
                        all_chunks['profiles'].append(chunk)

            except Exception as e:
                logger.error(f"✗ [{職業名稱}] 切分失敗：{e}")

        # 統計
        logger.info("\n" + "=" * 60)
        logger.info("Chunking 統計")
        logger.info("=" * 60)
        logger.info(f"  面試題目 chunks: {len(all_chunks['questions'])}")
        logger.info(f"  技能組 chunks: {len(all_chunks['skills'])}")
        logger.info(f"  職業描述 chunks: {len(all_chunks['profiles'])}")
        logger.info(f"  總計: {sum(len(v) for v in all_chunks.values())} chunks")
        logger.info("=" * 60)

        return all_chunks


def main():
    """測試 Chunk 構建器"""
    print("=" * 60)
    print("測試 Chunk 構建器")
    print("=" * 60)

    # 測試資料
    test_career = {
        "學院名稱": "人文及管理學院",
        "科系名稱": "應用經濟與管理學系",
        "職業名稱": "行政人員",
        "面試題目": [
            "請描述您曾經處理過的最複雜的行政任務。",
            "如何管理多項同時進行的工作？",
            "您如何確保檔案管理的準確性？"
        ],
        "相關技能": [
            "文書處理",
            "檔案管理",
            "溝通協調",
            "時間管理",
            "Office 軟體",
            "問題解決"
        ]
    }

    builder = ChunkBuilder()
    chunks = builder.chunk_career_data(test_career)

    print(f"\n總共生成 {len(chunks)} 個 chunks\n")

    # 顯示範例
    for idx, chunk in enumerate(chunks[:5], 1):
        print(f"【Chunk {idx}】")
        print(f"ID: {chunk['id']}")
        print(f"類型: {chunk['type']}")
        print(f"內容: {chunk['content'][:80]}...")
        print(f"Metadata: {chunk['metadata']}")
        print()


if __name__ == "__main__":
    main()
