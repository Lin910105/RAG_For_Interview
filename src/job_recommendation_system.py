"""
完整的職位推薦系統
整合 OCR、Embedding、RAG 檢索、職位推薦功能
"""
import os
import json
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from ocr_processor import OCRProcessor

# 載入 RAG 模組
import sys
sys.path.append(os.path.dirname(__file__))
from data_processing.chroma_initializer import ChromaDBInitializer
from rag import RAGRetriever, ResultProcessor


class JobRecommendationSystem:
    """職位推薦系統"""

    def __init__(self):
        """初始化系統"""
        print("初始化職位推薦系統（整合 RAG 檢索）...")

        # 載入 OCR 處理器
        self.ocr_processor = OCRProcessor()

        # 載入 Embedding 模型
        self.embedding_model = SentenceTransformer(
            "paraphrase-multilingual-MiniLM-L12-v2"
        )

        # 載入職業 embeddings
        self.load_career_embeddings()

        # 初始化 RAG 系統
        print("正在初始化 RAG 檢索系統...")
        try:
            self.chroma_init = ChromaDBInitializer()
            self.chroma_init.initialize()

            self.rag_retriever = RAGRetriever(
                chroma_client=self.chroma_init.get_client(),
                collections=self.chroma_init.get_collections()
            )
            print("✓ RAG 系統初始化成功")
        except Exception as e:
            print(f"⚠ RAG 系統初始化失敗：{e}")
            print("將使用傳統 Embedding 模式")
            self.rag_retriever = None

        print("系統初始化完成！\n")

    def load_career_embeddings(self):
        """載入職業 embeddings 和資料"""
        embeddings_dir = "../embeddings"

        # 載入 embeddings
        embeddings_file = os.path.join(embeddings_dir, "career_embeddings.npy")
        self.career_embeddings = np.load(embeddings_file)

        # 載入職業資料
        data_file = os.path.join(embeddings_dir, "career_data.pkl")
        with open(data_file, 'rb') as f:
            self.career_data = pickle.load(f)

        print(f"已載入 {len(self.career_data)} 個職業資料")

    def process_resume(self, resume_path):
        """
        處理履歷檔案，提取文字
        """
        print(f"\n處理履歷: {resume_path}")
        success, result = self.ocr_processor.process_file(resume_path)

        if success:
            # 提取所有頁面的文字
            all_text = []
            for page in result.get('pages', []):
                if page.get('full_text'):
                    all_text.append(page['full_text'])

            resume_text = "\n".join(all_text)
            if resume_text:
                print(f"[成功] OCR 完成，提取 {len(resume_text)} 字元")
                return resume_text
            else:
                print("[失敗] OCR 失敗：無法提取文字")
                return None
        else:
            print(f"[失敗] OCR 錯誤: {result.get('error', '未知錯誤')}")
            return None

    def extract_key_info(self, resume_text):
        """
        從履歷文字中提取關鍵資訊
        （簡化版，可以用 LLM 做更精細的提取）
        """
        info = {
            "技能": [],
            "學歷": [],
            "經驗": []
        }

        # 技能關鍵字
        skill_keywords = [
            "Python", "Java", "C++", "JavaScript", "React", "Vue",
            "機器學習", "深度學習", "AI", "資料分析", "SQL",
            "專案管理", "團隊協作", "溝通", "領導"
        ]

        for keyword in skill_keywords:
            if keyword in resume_text:
                info["技能"].append(keyword)

        # 學歷關鍵字
        edu_keywords = ["大學", "碩士", "博士", "學士", "資工", "電機", "管理"]
        for keyword in edu_keywords:
            if keyword in resume_text:
                info["學歷"].append(keyword)

        return info

    def create_query_embedding(self, resume_text):
        """
        為履歷建立 embedding
        """
        # 可以根據需要調整查詢文字的格式
        return self.embedding_model.encode([resume_text])[0]

    def find_matching_careers(self, resume_text, top_k=5, use_rag=True):
        """
        找出最匹配的職業（可選擇使用 RAG 或傳統 Embedding）
        """
        print("\n正在分析履歷並搜尋匹配職業...")

        results = []

        # 優先使用 RAG 檢索
        if use_rag and self.rag_retriever:
            print("使用 RAG 檢索職業推薦...")
            try:
                rag_results = self.rag_retriever.retrieve_career_recommendations(
                    resume_text=resume_text,
                    top_k=top_k,
                    include_skills=True
                )

                for rank, rag_item in enumerate(rag_results, 1):
                    metadata = rag_item.get('metadata', {})
                    result = {
                        "排名": rank,
                        "職業名稱": metadata.get("職業名稱", "未知"),
                        "科系名稱": metadata.get("科系名稱", "未知"),
                        "學院名稱": metadata.get("學院名稱", "未知"),
                        "相似度": rag_item.get('similarity', 0.0),
                        "相關技能": metadata.get("相關技能", []),
                        "面試題目": metadata.get("面試題目", []),
                        "匹配技能": rag_item.get('skills', [])
                    }
                    results.append(result)

                print(f"✓ RAG 檢索完成，找到 {len(results)} 個職業\n")
                return results

            except Exception as e:
                print(f"⚠ RAG 檢索失敗：{e}")
                print("切換到傳統 Embedding 模式...\n")

        # 傳統 Embedding 模式（備援）
        print("使用傳統 Embedding 模式...")

        # 建立查詢 embedding
        query_embedding = self.create_query_embedding(resume_text)

        # 計算餘弦相似度
        similarities = np.dot(self.career_embeddings, query_embedding) / (
            np.linalg.norm(self.career_embeddings, axis=1) *
            np.linalg.norm(query_embedding)
        )

        # 取得 top-k 結果
        top_indices = np.argsort(similarities)[::-1][:top_k]

        for rank, idx in enumerate(top_indices, 1):
            career = self.career_data[idx]
            similarity = similarities[idx]

            result = {
                "排名": rank,
                "職業名稱": career["職業名稱"],
                "科系名稱": career["科系名稱"],
                "學院名稱": career["學院名稱"],
                "相似度": float(similarity),
                "相關技能": career.get("相關技能", []),
                "面試題目": career.get("面試題目", [])
            }
            results.append(result)

        return results

    def generate_recommendation_report(self, results, output_file="recommendation_report.json"):
        """
        生成推薦報告
        """
        report = {
            "推薦職業": results,
            "建議": []
        }

        # 分析共同需要的技能
        all_skills = []
        for result in results:
            all_skills.extend(result["相關技能"])

        # 統計技能出現頻率
        skill_count = {}
        for skill in all_skills:
            skill_count[skill] = skill_count.get(skill, 0) + 1

        # 取得最常見的技能
        common_skills = sorted(skill_count.items(), key=lambda x: x[1], reverse=True)[:5]

        report["建議"].append({
            "類型": "技能建議",
            "內容": f"建議加強以下技能：{', '.join([s[0] for s in common_skills])}"
        })

        # 儲存報告
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print(f"\n推薦報告已儲存至: {output_file}")

        return report

    def print_results(self, results):
        """
        美化輸出結果
        """
        print("\n" + "=" * 70)
        print("職位推薦結果")
        print("=" * 70)

        for result in results:
            print(f"\n【{result['排名']}】{result['職業名稱']}")
            print(f"  科系: {result['科系名稱']}")
            print(f"  學院: {result['學院名稱']}")
            print(f"  匹配度: {result['相似度']:.1%}")

            print(f"\n  需要技能 ({len(result['相關技能'])} 項):")
            for skill in result['相關技能'][:5]:
                print(f"    • {skill}")

            print(f"\n  常見面試題目 ({len(result['面試題目'])} 題):")
            for i, question in enumerate(result['面試題目'][:3], 1):
                print(f"    {i}. {question}")

            print("-" * 70)

    def recommend_from_resume(self, resume_path, top_k=5):
        """
        從履歷檔案生成推薦
        """
        # 1. OCR 提取文字
        resume_text = self.process_resume(resume_path)

        if not resume_text:
            return None

        # 2. 找出匹配職業
        results = self.find_matching_careers(resume_text, top_k=top_k)

        # 3. 輸出結果
        self.print_results(results)

        # 4. 生成報告
        report = self.generate_recommendation_report(results)

        return results


def main():
    """主程式範例"""

    # 初始化系統
    system = JobRecommendationSystem()

    # 測試：使用文字查詢（如果沒有履歷圖片）
    print("\n" + "=" * 70)
    print("測試模式：直接使用文字查詢")
    print("=" * 70)

    test_text = """
    學歷：資訊工程學系
    技能：Python, 機器學習, TensorFlow, 資料分析, SQL
    經驗：曾參與AI專案開發，熟悉深度學習模型訓練
    """

    results = system.find_matching_careers(test_text, top_k=5)
    system.print_results(results)
    system.generate_recommendation_report(results)

    # 如果有履歷圖片，可以這樣使用：
    # system.recommend_from_image("path/to/resume.jpg", top_k=5)


if __name__ == "__main__":
    main()
