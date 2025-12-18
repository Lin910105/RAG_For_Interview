"""
個人化面試準備系統（RAG 核心版）

本系統完全基於 RAG（Retrieval-Augmented Generation）技術運作。
RAG 系統為必要組件，初始化或檢索失敗將導致系統無法運行。

流程：
1. 讀取履歷（resume/資料夾）
2. OCR → 按頁面切分 → 提取內容
3. 模型自由判斷職業（不限於資料庫）
4. 使用者確認職業
5. ⭐ RAG 檢索相關面試題目（核心功能，從 ChromaDB 精確檢索）
6. 向量搜索找相關職業（輔助參考）
7. 根據履歷內容生成個人化面試問題
8. 結合 RAG 檢索和資料庫問題
9. 直接開始面試練習
"""
import os
import sys
import json
import pickle
import numpy as np
from groq import Groq
from dotenv import load_dotenv
from ocr_processor import OCRProcessor
from sentence_transformers import SentenceTransformer

# 載入 RAG 模組
sys.path.append(os.path.dirname(__file__))
from data_processing.chroma_initializer import ChromaDBInitializer
from rag import RAGRetriever, ResultProcessor

# Windows 專用：底層輸入處理
if sys.platform == 'win32':
    import msvcrt

load_dotenv()




class InterviewPrepSystem:
    """個人化面試準備系統（RAG 核心版）

    本系統完全依賴 RAG 技術進行面試題目檢索與推薦。
    RAG 系統初始化失敗或檢索失敗將導致程式終止。
    """

    def __init__(self):
        """初始化系統"""
        print("=" * 70)
        print("個人化面試準備系統（RAG 核心版）")
        print("=" * 70)
        print("本系統完全基於 RAG 技術運作，提供最精確的面試題目推薦")
        print("=" * 70)
        print()

        # 載入 OCR
        self.ocr_processor = OCRProcessor()

        # 載入 Groq LLM
        self.groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.llm_model = "llama-3.3-70b-versatile"

        # 載入 Embedding 模型
        print("載入 Embedding 模型：paraphrase-multilingual-MiniLM-L12-v2...")
        self.embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        print("模型載入完成\n")

        # 載入職業資料庫和 embeddings
        self.load_career_database()

        # 初始化 RAG 系統（必要）
        print("正在初始化 RAG 檢索系統...")
        self.chroma_init = ChromaDBInitializer()
        self.chroma_init.initialize()

        self.rag_retriever = RAGRetriever(
            chroma_client=self.chroma_init.get_client(),
            collections=self.chroma_init.get_collections()
        )
        print("✓ RAG 系統初始化成功\n")

        # 為當前會話創建輸出資料夾
        self.setup_output_directory()

        print("系統初始化完成\n")

    def setup_output_directory(self):
        """設定輸出資料夾（使用者名稱 + 時間戳）"""
        import datetime

        # 詢問使用者名稱
        user_name = input("請輸入您的姓名（用於記錄）: ").strip()
        if not user_name:
            user_name = "匿名"

        # 生成時間戳
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        # 創建資料夾名稱：使用者_時間戳
        folder_name = f"{user_name}_{timestamp}"

        # 統一放在 output/users/ 下
        self.output_dir = os.path.join("../output", "users", folder_name)

        # 創建資料夾
        os.makedirs(self.output_dir, exist_ok=True)

        print(f"輸出資料夾：{self.output_dir}\n")

    def load_career_database(self):
        """載入職業資料庫並生成 embeddings"""
        embeddings_dir = "../embeddings"

        # 載入職業資料
        data_file = os.path.join(embeddings_dir, "career_data.pkl")
        with open(data_file, 'rb') as f:
            self.career_data = pickle.load(f)

        print(f"已載入 {len(self.career_data)} 個職業資料")

        # 生成職業 embeddings
        print("正在生成職業 embeddings...")
        career_texts = []
        for career in self.career_data:
            # 組合職業描述文字（學院 + 科系 + 職業 + 技能）
            text_parts = [
                f"學院：{career['學院名稱']}",
                f"科系：{career['科系名稱']}",
                f"職業：{career['職業名稱']}"
            ]

            # 加入技能（前 5 個）
            if career.get('相關技能'):
                skills = career['相關技能'][:5]
                text_parts.append(f"相關技能：{', '.join(skills)}")

            career_text = "。".join(text_parts)
            career_texts.append(career_text)

        # 生成 embeddings（正規化向量）
        self.career_embeddings = self.embedding_model.encode(
            career_texts,
            normalize_embeddings=True
        )

        print(f"已生成 {len(self.career_embeddings)} 個職業向量\n")

    def select_resume(self):
        """步驟1：輸入履歷路徑"""
        print("[步驟1] 輸入履歷路徑")
        print("-" * 70)

        while True:
            resume_path = input("請貼上履歷檔案的完整路徑: ").strip('"').strip("'")

            if not resume_path:
                print("未輸入路徑")
                continue

            if os.path.exists(resume_path):
                print(f"\n已選擇：{os.path.basename(resume_path)}\n")
                return resume_path
            else:
                print("檔案不存在，請重新輸入")
                retry = input("繼續？(Y/N): ").strip().upper()
                if retry != 'Y':
                    return None

    def extract_resume(self, resume_path):
        """步驟2：OCR 提取履歷內容"""
        print("[步驟2] OCR 提取履歷內容")
        print("-" * 70)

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
                print(f"\n內容預覽：\n{resume_text[:300]}...\n")
                return resume_text
            else:
                print("OCR 失敗：無法提取文字")
                return None
        else:
            print(f"OCR 失敗：{result.get('error', '未知錯誤')}")
            return None

    def infer_career(self, resume_text):
        """步驟3：使用 LLM 自由判斷職業（不限於資料庫）"""
        print("[步驟3] 使用 LLM 判斷職業")
        print("-" * 70)

        prompt = f"""你是專業的職涯顧問。請根據以下履歷內容，判斷最適合的職業名稱。

履歷內容：
{resume_text[:1500]}

請直接回答一個最匹配的職業名稱即可（例如：軟體工程師、資料分析師、產品經理等），不需要其他說明。"""

        try:
            print("正在分析...")

            response = self.groq_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是專業的職涯顧問。請用繁體中文，直接回答職業名稱。"
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=100
            )

            career_name = response.choices[0].message.content.strip()
            print(f"\n推斷職業：{career_name}\n")

            return career_name

        except Exception as e:
            print(f"LLM 推斷失敗：{e}")
            return None

    def confirm_career(self, suggested_career):
        """步驟4：確認職業"""
        print("[步驟4] 確認職業")
        print("-" * 70)

        if suggested_career:
            print(f"推斷職業：{suggested_career}")
            confirm = input("\n是否正確？(Y/N): ").strip().upper()

            if confirm == 'Y':
                return suggested_career
            else:
                manual_career = input("請輸入正確職業：").strip()
                return manual_career if manual_career else suggested_career
        else:
            manual_career = input("無法自動推斷，請手動輸入職業：").strip()
            return manual_career

    def find_related_careers(self, career_name, top_k=3):
        """
        使用向量搜索找相關職業

        Args:
            career_name: 推斷出的職業名稱
            top_k: 返回前 k 個相關職業

        Returns:
            list: 相關職業的資料列表
        """
        print(f"\n[步驟5] 使用向量搜索與「{career_name}」相關的職業")
        print("-" * 70)

        # 1. 將查詢職業轉成 embedding
        print("正在計算向量相似度...")
        query_embedding = self.embedding_model.encode(
            [career_name],
            normalize_embeddings=True
        )[0]

        # 2. 計算 cosine similarity
        # cosine_similarity = dot(query, career) / (norm(query) * norm(career))
        # 因為 embeddings 已經正規化，所以直接算 dot product
        similarities = []
        for idx, career_emb in enumerate(self.career_embeddings):
            similarity = np.dot(query_embedding, career_emb)
            similarities.append((idx, similarity))

        # 3. 排序並取 top-k
        similarities.sort(key=lambda x: x[1], reverse=True)
        top_indices = [idx for idx, sim in similarities[:top_k]]

        related_careers = []
        print(f"\n找到 {top_k} 個最相關的職業：")

        for rank, idx in enumerate(top_indices, 1):
            career = self.career_data[idx]
            similarity = similarities[rank-1][1]

            print(f"  {rank}. {career['職業名稱']} (相似度: {similarity:.3f})")
            print(f"     科系: {career['科系名稱']}, 學院: {career['學院名稱']}")

            related_careers.append(career)

        print()
        return related_careers

    def generate_personalized_questions(self, resume_text, career_name, related_careers):
        """步驟6：生成個人化面試問題（使用 RAG 檢索 + 相關職業）"""
        print("\n[步驟6] 生成個人化面試問題（使用 RAG 檢索）")
        print("-" * 70)

        # === RAG 檢索相關面試題目（必要） ===
        print("正在使用 RAG 檢索相關面試題目...")
        retrieved_questions = self.rag_retriever.retrieve_interview_questions(
            query=resume_text,
            career_name=career_name,
            top_k=15
        )

        # 格式化為 context
        rag_context = ResultProcessor.format_for_llm(
            retrieved_questions,
            max_tokens=1000
        )
        print(f"✓ RAG 檢索到 {len(retrieved_questions)} 個相關題目\n")

        # === 合併相關職業的參考問題（傳統方法） ===
        all_reference_questions = []
        for career in related_careers:
            if career.get("面試題目"):
                all_reference_questions.extend(career["面試題目"])

        # 去重並限制數量
        reference_questions = list(set(all_reference_questions))[:10]

        reference_text = ""
        if reference_questions:
            reference_text = f"""
參考資料庫問題（來自相關職業）：
{chr(10).join([f"{i+1}. {q}" for i, q in enumerate(reference_questions)])}
"""

        # === 組合 prompt ===
        prompt = f"""你是資深的HR和面試官。請根據以下履歷內容，為「{career_name}」職位設計 10 個面試問題。

履歷內容：
{resume_text[:1200]}

【RAG 檢索的相關題目】（優先參考）：
{rag_context}

{reference_text}

要求：
1. 前 5 題：根據履歷中的實際經驗、技能、專案提問（個人化問題）
2. 後 5 題：針對該職位的專業能力、情境處理提問（通用問題）
3. 問題要具體、有深度，能考驗應徵者的實力
4. 可以參考上述 RAG 檢索和資料庫問題，但要根據履歷內容進行調整

請以 JSON 格式回應：
{{
  "個人化問題": [
    {{"問題": "...", "類型": "經驗/技能/專案"}},
    ...
  ],
  "通用問題": [
    {{"問題": "...", "類型": "專業/情境/能力"}},
    ...
  ]
}}

只回傳 JSON。"""

        try:
            print("正在生成問題...\n")

            response = self.groq_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是專業的HR，擅長設計面試問題。請用繁體中文回答，只回傳 JSON。"
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=2000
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

            questions_data = json.loads(result_text)

            return questions_data

        except Exception as e:
            print(f"問題生成失敗：{e}")
            return None

    def generate_report(self, resume_text, career_name, questions_data, related_careers):
        """步驟7：生成面試準備報告"""
        print("\n[步驟7] 生成面試準備報告")
        print("-" * 70)

        # 合併所有相關職業的技能
        all_skills = []
        for career in related_careers:
            if career.get("相關技能"):
                all_skills.extend(career["相關技能"])

        # 去重
        unique_skills = list(set(all_skills))

        report = {
            "推斷職業": career_name,
            "相關職業": [career["職業名稱"] for career in related_careers],
            "個人化問題": questions_data.get("個人化問題", []),
            "通用問題": questions_data.get("通用問題", []),
            "建議技能": unique_skills[:15],  # 限制技能數量
            "參考來源": [
                {
                    "職業": career["職業名稱"],
                    "科系": career["科系名稱"],
                    "學院": career["學院名稱"]
                }
                for career in related_careers
            ]
        }

        # 儲存報告（使用專屬資料夾）
        output_file = os.path.join(self.output_dir, "interview_prep_report.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print(f"報告已儲存：{output_file}\n")

        return report

    def read_multiline_input(self):
        """讀取多行輸入（Ctrl+Z 結束）"""
        print(">>> 請輸入你的回答（Enter 換行，Ctrl+Z 結束）:")

        if sys.platform == 'win32':
            # Windows: 使用 getwch 讀取 Unicode 字元
            lines = []
            current_line = []

            while True:
                try:
                    # 直接讀取字元（會阻塞等待輸入）
                    char = msvcrt.getwch()

                    # Ctrl+Z (會回傳 '\x1a')
                    if char == '\x1a':
                        # 不輸出 ^Z，直接結束
                        if current_line:
                            lines.append(''.join(current_line))
                        print()  # 換行
                        break

                    # Enter (在 Windows 上會回傳 '\r')
                    elif char == '\r':
                        lines.append(''.join(current_line))
                        current_line = []
                        print()  # 換行

                    # 忽略 \n (可能跟在 \r 後面)
                    elif char == '\n':
                        pass  # 直接忽略

                    # Backspace (會回傳 '\x08')
                    elif char == '\x08':
                        if current_line:
                            current_line.pop()
                            # 刪除顯示的字元
                            print('\b \b', end='', flush=True)

                    # 一般字元（包含中文）
                    elif char >= ' ':
                        current_line.append(char)
                        print(char, end='', flush=True)

                except Exception as e:
                    # 如果有錯誤，繼續
                    pass

            return '\n'.join(lines).strip()

        else:
            # Mac/Linux: 使用標準輸入
            lines = []
            try:
                while True:
                    line = input()
                    lines.append(line)
            except EOFError:
                pass

            return '\n'.join(lines).strip()

    def practice_mode(self, report):
        """步驟7：面試模式（直接開始）"""
        # 合併所有問題
        all_questions = []
        for item in report['個人化問題']:
            all_questions.append(("個人化", item['問題']))
        for item in report['通用問題']:
            all_questions.append(("通用", item['問題']))

        # 練習紀錄
        practice_log = []

        # 開始面試（直接問問題）
        print("\n" + "=" * 70)
        print("開始面試")
        print("=" * 70 + "\n")

        for idx, (qtype, question) in enumerate(all_questions, 1):
            # 直接出題
            print(f"{question}\n")

            # 讀取使用者回答
            user_answer = self.read_multiline_input()

            # 記錄回答（不顯示任何提示）
            practice_log.append({
                "題號": idx,
                "問題": question,
                "類型": qtype,
                "回答": user_answer if user_answer else "（未回答）"
            })

            # 不顯示任何進度或提示，直接問下一題
            print()  # 空一行

        # 儲存練習紀錄（使用專屬資料夾）
        log_file = os.path.join(self.output_dir, "practice_log.json")
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(practice_log, f, ensure_ascii=False, indent=2)

        print("=" * 70)
        print("面試結束")
        print("=" * 70)
        answered_count = sum(1 for log in practice_log if log['回答'] != "（未回答）")
        print(f"完成題數：{answered_count}/{len(all_questions)} 題")
        print(f"練習紀錄已儲存：{log_file}")
        print("=" * 70)

    def run(self):
        """執行完整流程"""
        # 步驟1：選擇履歷
        resume_path = self.select_resume()
        if not resume_path:
            return

        # 步驟2：OCR 提取（按頁面切分）
        resume_text = self.extract_resume(resume_path)
        if not resume_text:
            return

        # 步驟3：LLM 自由判斷職業
        suggested_career = self.infer_career(resume_text)

        # 步驟4：確認職業
        final_career = self.confirm_career(suggested_career)

        # 步驟5：使用向量搜索找相關職業
        related_careers = self.find_related_careers(final_career, top_k=3)

        # 步驟6：生成個人化問題（參考相關職業）
        questions_data = self.generate_personalized_questions(
            resume_text, final_career, related_careers
        )

        if not questions_data:
            return

        # 步驟7：生成報告（不顯示）
        report = self.generate_report(
            resume_text, final_career, questions_data, related_careers
        )

        # 步驟8：直接開始面試
        self.practice_mode(report)


def main():
    """主程式"""
    system = InterviewPrepSystem()
    system.run()


if __name__ == "__main__":
    main()
