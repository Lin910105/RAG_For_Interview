"""
結果處理器
對檢索結果進行後處理：去重、重排序、格式化
"""
import logging
from typing import List, Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ResultProcessor:
    """結果處理器"""

    @staticmethod
    def format_for_llm(results: List[Dict], max_tokens: int = 1500) -> str:
        """
        將檢索結果格式化為 LLM prompt 的參考上下文

        Args:
            results: 檢索結果列表
            max_tokens: 最大 token 數（粗略估計）

        Returns:
            str: 格式化的上下文文本
        """
        if not results:
            return "（未檢索到相關參考資料）"

        context_parts = []
        total_length = 0
        max_chars = max_tokens * 4  # 粗略估計：1 token ≈ 4 字元

        for idx, result in enumerate(results, 1):
            # 構建單條參考
            content = result.get('content', '')
            metadata = result.get('metadata', {})
            similarity = result.get('similarity', 0)

            item_text = f"""
【參考 {idx}】
內容：{content}
來源：{metadata.get('職業名稱', 'N/A')} - {metadata.get('科系名稱', 'N/A')}
相似度：{similarity:.0%}
"""

            item_length = len(item_text)

            # 檢查是否超過限制
            if total_length + item_length > max_chars:
                logger.info(f"已達最大長度限制，停止添加（已添加 {idx-1} 個參考）")
                break

            context_parts.append(item_text.strip())
            total_length += item_length

        context = "\n\n".join(context_parts)

        return context

    @staticmethod
    def deduplicate(results: List[Dict], key: str = 'content') -> List[Dict]:
        """
        去除重複結果

        Args:
            results: 結果列表
            key: 用於判斷重複的鍵（預設為 'content'）

        Returns:
            List[Dict]: 去重後的結果
        """
        seen = set()
        unique = []

        for result in results:
            value = result.get(key, '')

            if value and value not in seen:
                seen.add(value)
                unique.append(result)

        logger.info(f"去重：{len(results)} -> {len(unique)}")
        return unique

    @staticmethod
    def filter_by_similarity(
        results: List[Dict],
        min_similarity: float = 0.5
    ) -> List[Dict]:
        """
        根據相似度過濾結果

        Args:
            results: 結果列表
            min_similarity: 最小相似度閾值

        Returns:
            List[Dict]: 過濾後的結果
        """
        filtered = [
            r for r in results
            if r.get('similarity', 0) >= min_similarity
        ]

        logger.info(f"相似度過濾（>= {min_similarity}）：{len(results)} -> {len(filtered)}")
        return filtered

    @staticmethod
    def rerank_by_diversity(results: List[Dict], max_per_career: int = 3) -> List[Dict]:
        """
        重排序以增加多樣性（限制每個職業的結果數量）

        Args:
            results: 結果列表
            max_per_career: 每個職業最多保留的結果數

        Returns:
            List[Dict]: 重排序後的結果
        """
        career_counts = {}
        reranked = []

        for result in results:
            career_name = result.get('metadata', {}).get('職業名稱', 'unknown')

            # 檢查該職業已有幾個結果
            count = career_counts.get(career_name, 0)

            if count < max_per_career:
                reranked.append(result)
                career_counts[career_name] = count + 1

        logger.info(f"多樣性重排序（每職業 max={max_per_career}）：{len(results)} -> {len(reranked)}")
        return reranked

    @staticmethod
    def format_for_display(results: List[Dict]) -> str:
        """
        格式化為便於顯示的文本

        Args:
            results: 結果列表

        Returns:
            str: 格式化的顯示文本
        """
        if not results:
            return "沒有檢索結果"

        output_lines = []
        output_lines.append("=" * 60)
        output_lines.append(f"檢索結果（共 {len(results)} 個）")
        output_lines.append("=" * 60)

        for idx, result in enumerate(results, 1):
            content = result.get('content', '')
            metadata = result.get('metadata', {})
            similarity = result.get('similarity', 0)

            output_lines.append(f"\n【{idx}】")
            output_lines.append(f"內容：{content[:100]}...")
            output_lines.append(f"職業：{metadata.get('職業名稱', 'N/A')}")
            output_lines.append(f"科系：{metadata.get('科系名稱', 'N/A')}")
            output_lines.append(f"相似度：{similarity:.2%}")
            output_lines.append("-" * 60)

        return "\n".join(output_lines)

    @staticmethod
    def summarize_results(results: List[Dict]) -> Dict:
        """
        統計檢索結果

        Args:
            results: 結果列表

        Returns:
            Dict: 統計資訊
        """
        if not results:
            return {
                'total': 0,
                'avg_similarity': 0,
                'careers': []
            }

        # 統計
        total = len(results)
        avg_similarity = sum(r.get('similarity', 0) for r in results) / total

        # 統計職業分布
        career_counts = {}
        for result in results:
            career = result.get('metadata', {}).get('職業名稱', 'unknown')
            career_counts[career] = career_counts.get(career, 0) + 1

        summary = {
            'total': total,
            'avg_similarity': avg_similarity,
            'careers': [
                {'name': career, 'count': count}
                for career, count in sorted(
                    career_counts.items(),
                    key=lambda x: x[1],
                    reverse=True
                )
            ]
        }

        return summary


def main():
    """測試結果處理器"""
    print("=" * 60)
    print("測試結果處理器")
    print("=" * 60)

    # 模擬檢索結果
    test_results = [
        {
            'id': '1',
            'content': '請描述您的程式設計經驗？',
            'metadata': {'職業名稱': '軟體工程師', '科系名稱': '資訊工程學系'},
            'similarity': 0.85
        },
        {
            'id': '2',
            'content': '您如何進行資料分析？',
            'metadata': {'職業名稱': '資料分析師', '科系名稱': '資訊工程學系'},
            'similarity': 0.78
        },
        {
            'id': '3',
            'content': '請描述您的團隊合作經驗。',
            'metadata': {'職業名稱': '軟體工程師', '科系名稱': '資訊工程學系'},
            'similarity': 0.65
        },
        {
            'id': '4',
            'content': '請描述您的程式設計經驗？',  # 重複
            'metadata': {'職業名稱': '前端工程師', '科系名稱': '資訊工程學系'},
            'similarity': 0.60
        }
    ]

    processor = ResultProcessor()

    # 測試 1: 格式化為 LLM context
    print("\n【測試 1: 格式化為 LLM context】")
    context = processor.format_for_llm(test_results, max_tokens=500)
    print(context[:300])
    print("...")

    # 測試 2: 去重
    print("\n【測試 2: 去重】")
    unique_results = processor.deduplicate(test_results)
    print(f"原始數量：{len(test_results)}")
    print(f"去重後：{len(unique_results)}")

    # 測試 3: 相似度過濾
    print("\n【測試 3: 相似度過濾】")
    filtered_results = processor.filter_by_similarity(test_results, min_similarity=0.7)
    print(f"過濾後（>= 0.7）：{len(filtered_results)}")

    # 測試 4: 統計
    print("\n【測試 4: 統計結果】")
    summary = processor.summarize_results(test_results)
    print(f"總數：{summary['total']}")
    print(f"平均相似度：{summary['avg_similarity']:.2%}")
    print(f"職業分布：")
    for career_info in summary['careers']:
        print(f"  - {career_info['name']}: {career_info['count']}")


if __name__ == "__main__":
    main()
