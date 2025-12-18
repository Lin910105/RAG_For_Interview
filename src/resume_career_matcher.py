"""
履歷職業配對系統
流程：履歷圖片 → OCR → Chunks → LLM判斷職業 → RAG 檢索 → 推薦面試題目
"""
import os
import json
import pickle
import numpy as np
from groq import Groq
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from ocr_processor import OCRProcessor

# 載入 RAG 模組
import sys
sys.path.append(os.path.dirname(__file__))
from data_processing.chroma_initializer import ChromaDBInitializer
from rag import RAGRetriever, ResultProcessor

load_dotenv()


class ResumeCareerMatcher:
    """履歷職業配對系統"""

    def __init__(self):
        """初始化系統"""
        print("初始化履歷職業配對系統（整合 RAG 檢索）...")

        # 載入 OCR 處理器
        self.ocr_processor = OCRProcessor()

        # 載入 Groq LLM
        self.groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.llm_model = "llama-3.3-70b-versatile"

        # 載入職業資料
        self.load_career_database()

        # 載入 Embedding 系統
        self.embedding_model = SentenceTransformer(
            "paraphrase-multilingual-MiniLM-L12-v2"
        )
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
            print("將使用傳統模式")
            self.rag_retriever = None

        print("系統初始化完成\n")

    def load_career_database(self):
        """載入職業資料庫"""
        embeddings_dir = "../embeddings"
        data_file = os.path.join(embeddings_dir, "career_data.pkl")

        with open(data_file, 'rb') as f:
            self.career_data = pickle.load(f)

        # 建立職業名稱列表（供 LLM 參考）
        self.career_list = [
            career["職業名稱"] for career in self.career_data
        ]

        print(f"已載入 {len(self.career_list)} 個職業資料")

    def load_career_embeddings(self):
        """載入職業 embeddings"""
        embeddings_dir = "../embeddings"
        embeddings_file = os.path.join(embeddings_dir, "career_embeddings.npy")
        self.career_embeddings = np.load(embeddings_file)

    def extract_resume_text(self, resume_path):
        """
        步驟1：使用 OCR 提取履歷文字
        """
        print("\n[步驟1] OCR 提取履歷文字")
        print("-" * 60)

        success, result = self.ocr_processor.process_file(resume_path)

        if success:
            # 提取所有頁面的文字
            all_text = []
            for page in result.get('pages', []):
                if page.get('full_text'):
                    all_text.append(page['full_text'])

            resume_text = "\n".join(all_text)
            if resume_text:
                print(f"提取成功，共 {len(resume_text)} 字元")
                print(f"預覽：{resume_text[:150]}...\n")
                return resume_text
            else:
                print("OCR 失敗：無法提取文字")
                return None
        else:
            print(f"OCR 失敗：{result.get('error', '未知錯誤')}")
            return None

    def analyze_resume_with_llm(self, resume_text):
        """
        步驟2：使用 LLM 分析履歷並推薦職業（使用 RAG 輔助）
        """
        print("\n[步驟2] LLM 分析履歷並推薦職業（使用 RAG 輔助）")
        print("-" * 60)

        # 使用 RAG 檢索推薦職業
        rag_suggestions = ""
        if self.rag_retriever:
            print("正在使用 RAG 檢索相關職業...")
            try:
                rag_careers = self.rag_retriever.retrieve_career_recommendations(
                    resume_text=resume_text,
                    top_k=10,
                    include_skills=True
                )

                # 提取職業名稱和相似度
                rag_career_names = []
                for item in rag_careers[:5]:
                    metadata = item.get('metadata', {})
                    career_name = metadata.get('職業名稱', '')
                    similarity = item.get('similarity', 0)
                    if career_name:
                        rag_career_names.append(f"{career_name} (相似度: {similarity:.2f})")

                rag_suggestions = "\n".join(rag_career_names)
                print(f"✓ RAG 檢索到 {len(rag_career_names)} 個推薦職業\n")
            except Exception as e:
                print(f"⚠ RAG 檢索失敗：{e}\n")

        # 準備職業列表（每次最多給50個職業，避免 token 過多）
        career_sample = self.career_list[:50]

        prompt = f"""你是專業的職涯顧問。請根據以下履歷內容，推薦最適合的 5 個職業。

履歷內容：
{resume_text[:1000]}

可選職業列表（共 {len(self.career_list)} 個職業，以下列出部分）：
{', '.join(career_sample)}

【RAG 系統推薦】（可參考）：
{rag_suggestions if rag_suggestions else "無"}

請以 JSON 格式回應，包含：
1. "推薦職業": 列出 5 個最匹配的職業名稱
2. "推薦理由": 每個職業的推薦理由（一句話）

回應格式範例：
{{
  "推薦職業": [
    {{"職業": "軟體工程師", "理由": "具備 Python 與程式設計經驗"}},
    {{"職業": "資料分析師", "理由": "有資料處理與分析能力"}}
  ]
}}

請直接回傳 JSON，不要其他說明。"""

        try:
            print("正在呼叫 LLM 分析...")

            response = self.groq_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是專業的職涯顧問，精通履歷分析和職業配對。請用繁體中文回答，並只回傳 JSON 格式。"
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.3,
                max_tokens=1000
            )

            result_text = response.choices[0].message.content.strip()

            # 清理 JSON
            if result_text.startswith("```json"):
                result_text = result_text[7:]
            if result_text.startswith("```"):
                result_text = result_text[3:]
            if result_text.endswith("```"):
                result_text = result_text[:-3]
            result_text = result_text.strip()

            # 解析結果
            llm_result = json.loads(result_text)

            print("\nLLM 推薦結果：")
            for i, item in enumerate(llm_result.get("推薦職業", []), 1):
                print(f"  {i}. {item['職業']} - {item['理由']}")

            return llm_result

        except Exception as e:
            print(f"LLM 分析失敗：{e}")
            return None

    def find_career_details(self, career_names):
        """
        步驟3：根據職業名稱找出完整資料（技能、面試題目）
        """
        print("\n[步驟3] 查找職業詳細資料")
        print("-" * 60)

        career_details = []

        for career_name in career_names:
            # 在資料庫中搜尋
            for career in self.career_data:
                if career["職業名稱"] == career_name:
                    career_details.append(career)
                    print(f"找到：{career_name}")
                    break

        return career_details

    def generate_final_report(self, llm_result, career_details):
        """
        步驟4：生成最終報告
        """
        print("\n[步驟4] 生成面試準備報告")
        print("-" * 60)

        report = {
            "推薦職業": [],
            "總結": ""
        }

        # 合併 LLM 推薦理由和職業詳細資料
        for i, llm_item in enumerate(llm_result.get("推薦職業", [])):
            career_name = llm_item["職業"]
            reason = llm_item["理由"]

            # 找出對應的詳細資料
            detail = None
            for career in career_details:
                if career["職業名稱"] == career_name:
                    detail = career
                    break

            if detail:
                report["推薦職業"].append({
                    "排名": i + 1,
                    "職業名稱": career_name,
                    "推薦理由": reason,
                    "科系": detail["科系名稱"],
                    "學院": detail["學院名稱"],
                    "相關技能": detail.get("相關技能", []),
                    "面試題目": detail.get("面試題目", [])
                })

        # 儲存報告
        output_file = "../output/interview_preparation_report.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print(f"\n報告已儲存：{output_file}")

        return report

    def print_report(self, report):
        """美化輸出報告"""
        print("\n" + "=" * 70)
        print("面試準備報告")
        print("=" * 70)

        for item in report["推薦職業"]:
            print(f"\n【{item['排名']}】{item['職業名稱']}")
            print(f"  推薦理由：{item['推薦理由']}")
            print(f"  所屬科系：{item['科系']}")
            print(f"  所屬學院：{item['學院']}")

            print(f"\n  必備技能 ({len(item['相關技能'])} 項)：")
            for skill in item['相關技能'][:5]:
                print(f"    - {skill}")

            print(f"\n  面試題目 ({len(item['面試題目'])} 題)：")
            for i, question in enumerate(item['面試題目'][:5], 1):
                print(f"    {i}. {question}")

            print("-" * 70)

    def process_resume(self, resume_path):
        """
        完整流程：履歷 → OCR → LLM 判斷職業 → 推薦面試題目
        """
        print("=" * 70)
        print("履歷職業配對系統 - 完整流程")
        print("=" * 70)

        # 步驟1：OCR 提取文字
        resume_text = self.extract_resume_text(resume_path)
        if not resume_text:
            return None

        # 步驟2：LLM 分析並推薦職業
        llm_result = self.analyze_resume_with_llm(resume_text)
        if not llm_result:
            return None

        # 提取職業名稱
        career_names = [item["職業"] for item in llm_result.get("推薦職業", [])]

        # 步驟3：查找職業詳細資料
        career_details = self.find_career_details(career_names)

        # 步驟4：生成報告
        report = self.generate_final_report(llm_result, career_details)

        # 輸出報告
        self.print_report(report)

        return report


def main():
    """主程式"""

    # 初始化系統
    matcher = ResumeCareerMatcher()

    # 測試：使用文字輸入（如果沒有履歷圖片）
    print("\n測試模式：直接使用文字分析")
    test_text = """
    姓名：王小明
    學歷：資訊工程學系 碩士
    技能：Python, TensorFlow, PyTorch, 深度學習, 機器學習, 資料分析
    經驗：
    - AI研究助理 (2年)
    - 開發過影像辨識模型
    - 熟悉神經網路訓練與優化
    專案：
    - 人臉辨識系統
    - 自然語言處理專案
    """

    llm_result = matcher.analyze_resume_with_llm(test_text)

    if llm_result:
        career_names = [item["職業"] for item in llm_result.get("推薦職業", [])]
        career_details = matcher.find_career_details(career_names)
        report = matcher.generate_final_report(llm_result, career_details)
        matcher.print_report(report)

    # 如果有履歷圖片：
    # matcher.process_resume("path/to/resume.jpg")


if __name__ == "__main__":
    main()
