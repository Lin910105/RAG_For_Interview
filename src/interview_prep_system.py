"""
個人化面試準備系統
流程：
1. 讀取履歷（resume/資料夾）
2. OCR → 提取內容 → 判斷職業
3. 使用者確認職業
4. 根據履歷內容生成個人化面試問題
5. 參考資料庫問題做變化（使用 RAG 檢索）
"""
import os
import json
import pickle
from groq import Groq
from dotenv import load_dotenv
from ocr_processor import OCRProcessor

# 載入 RAG 模組
import sys
sys.path.append(os.path.dirname(__file__))
from data_processing.chroma_initializer import ChromaDBInitializer
from rag import RAGRetriever, ResultProcessor

load_dotenv()


class InterviewPrepSystem:
    """個人化面試準備系統"""

    def __init__(self):
        """初始化系統"""
        print("=" * 70)
        print("個人化面試準備系統（整合 RAG 檢索）")
        print("=" * 70)
        print()

        # 載入 OCR
        self.ocr_processor = OCRProcessor()

        # 載入 Groq LLM
        self.groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.llm_model = "llama-3.3-70b-versatile"

        # 載入職業資料庫
        self.load_career_database()

        # 初始化 RAG 系統
        print("正在初始化 RAG 檢索系統...")
        try:
            self.chroma_init = ChromaDBInitializer()
            self.chroma_init.initialize()

            self.rag_retriever = RAGRetriever(
                chroma_client=self.chroma_init.get_client(),
                collections=self.chroma_init.get_collections()
            )
            print("✓ RAG 系統初始化成功\n")
        except Exception as e:
            print(f"⚠ RAG 系統初始化失敗：{e}")
            print("將使用傳統模式（不使用 RAG 檢索）\n")
            self.rag_retriever = None

        print("系統初始化完成\n")

    def load_career_database(self):
        """載入職業資料庫"""
        embeddings_dir = "../embeddings"
        data_file = os.path.join(embeddings_dir, "career_data.pkl")

        with open(data_file, 'rb') as f:
            self.career_data = pickle.load(f)

        print(f"已載入 {len(self.career_data)} 個職業資料\n")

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
        """步驟3：判斷職業"""
        print("[步驟3] 分析履歷並判斷職業")
        print("-" * 70)

        # 簡化版：列出部分職業供參考
        career_sample = [career["職業名稱"] for career in self.career_data[:30]]

        prompt = f"""請分析以下履歷，判斷最適合的職業（1個）。

履歷內容：
{resume_text[:800]}

參考職業列表：
{', '.join(career_sample)}

請直接回答職業名稱，不要其他說明。如果履歷中有明確提到想應徵的職位，請以該職位為主。"""

        try:
            response = self.groq_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": "你是專業的職涯顧問。請用繁體中文簡短回答，只回答職業名稱。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=100
            )

            career_suggestion = response.choices[0].message.content.strip()
            print(f"\n系統判斷職業：{career_suggestion}\n")

            return career_suggestion

        except Exception as e:
            print(f"職業判斷失敗：{e}")
            return None

    def confirm_career(self, suggested_career):
        """步驟4：確認職業"""
        print("[步驟4] 確認職業")
        print("-" * 70)

        print(f"系統判斷：{suggested_career}")

        confirm = input("\n是否正確？(Y/N): ").strip().upper()

        if confirm == 'Y':
            final_career = suggested_career
        else:
            final_career = input("請輸入正確的職業名稱: ").strip()

        print(f"\n確認職業：{final_career}\n")
        return final_career

    def find_career_data(self, career_name):
        """查找職業資料"""
        for career in self.career_data:
            if career_name in career["職業名稱"] or career["職業名稱"] in career_name:
                return career
        return None

    def generate_personalized_questions(self, resume_text, career_name, career_data):
        """步驟5：生成個人化面試問題（使用 RAG 檢索）"""
        print("[步驟5] 生成個人化面試問題（使用 RAG 檢索）")
        print("-" * 70)

        # 取得資料庫中的參考問題
        reference_questions = career_data.get("面試題目", []) if career_data else []
        reference_skills = career_data.get("相關技能", []) if career_data else []

        # 使用 RAG 檢索相關面試題目
        rag_context = ""
        if self.rag_retriever:
            print("正在使用 RAG 檢索相關面試題目...")
            try:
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
                print(f"✓ 檢索到 {len(retrieved_questions)} 個相關題目\n")
            except Exception as e:
                print(f"⚠ RAG 檢索失敗：{e}\n")
                rag_context = ""

        # 準備 prompt（包含 RAG 檢索的題目）
        prompt = f"""你是資深的HR和面試官。請根據以下履歷內容，為「{career_name}」職位設計 10 個面試問題。

履歷內容：
{resume_text[:1200]}

目標職位：{career_name}

要求：
1. 前 5 題：根據履歷中的實際經驗、技能、專案提問（個人化問題）
2. 後 5 題：針對該職位的專業能力、情境處理提問（通用問題）

參考技能：{', '.join(reference_skills[:5])}

【參考題庫】（可參考但不要完全照抄）：
{rag_context if rag_context else "無"}

請以 JSON 格式回應：
{{
  "個人化問題": [
    {{"問題": "根據您履歷中提到的 XX 專案...", "類型": "專案經驗"}},
    ...
  ],
  "通用問題": [
    {{"問題": "請描述您如何處理...", "類型": "情境處理"}},
    ...
  ]
}}

只回傳 JSON，不要其他說明。"""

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

    def generate_report(self, resume_text, career_name, questions_data, career_data):
        """步驟6：生成面試準備報告"""
        print("\n[步驟6] 生成面試準備報告")
        print("-" * 70)

        report = {
            "職業": career_name,
            "科系": career_data.get("科系名稱", "未知") if career_data else "未知",
            "學院": career_data.get("學院名稱", "未知") if career_data else "未知",
            "個人化問題": questions_data.get("個人化問題", []),
            "通用問題": questions_data.get("通用問題", []),
            "建議技能": career_data.get("相關技能", []) if career_data else [],
            "資料庫參考問題": career_data.get("面試題目", []) if career_data else []
        }

        # 儲存報告
        output_file = "../output/personalized_interview_prep.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print(f"報告已儲存：{output_file}\n")

        return report

    def print_report(self, report):
        """美化輸出報告"""
        print("\n" + "=" * 70)
        print("面試準備報告")
        print("=" * 70)

        print(f"\n目標職位：{report['職業']}")
        print(f"所屬科系：{report['科系']}")
        print(f"所屬學院：{report['學院']}")

        print("\n" + "-" * 70)
        print("【個人化面試問題】（根據您的履歷）")
        print("-" * 70)

        for i, item in enumerate(report['個人化問題'], 1):
            print(f"\n{i}. {item['問題']}")
            print(f"   類型：{item['類型']}")

        print("\n" + "-" * 70)
        print("【通用面試問題】（該職位常見問題）")
        print("-" * 70)

        for i, item in enumerate(report['通用問題'], 1):
            print(f"\n{i}. {item['問題']}")
            print(f"   類型：{item['類型']}")

        print("\n" + "-" * 70)
        print("【建議加強技能】")
        print("-" * 70)

        for i, skill in enumerate(report['建議技能'][:8], 1):
            print(f"  {i}. {skill}")

        print("\n" + "=" * 70)

    def read_multiline_input(self):
        """讀取多行輸入（Ctrl+D 或 Ctrl+Z 結束）"""
        lines = []
        try:
            while True:
                line = input()
                lines.append(line)
        except EOFError:
            pass

        answer = "\n".join(lines)
        return answer.strip()

    def evaluate_answer(self, question, user_answer, career_name):
        """使用 LLM 評估使用者的回答"""
        print("\n正在評估您的回答...")

        prompt = f"""你是資深的面試官。請評估以下面試問題的回答。

職位：{career_name}
問題：{question}

應徵者回答：
{user_answer}

請提供：
1. 評分（1-10分）
2. 優點（2-3點）
3. 可改進之處（2-3點）
4. 建議回答方向

請以 JSON 格式回應：
{{
  "評分": 8,
  "優點": ["清楚表達經驗", "具體舉例"],
  "改進建議": ["可以更深入說明技術細節"],
  "建議方向": "可以多強調..."
}}

只回傳 JSON。"""

        try:
            response = self.groq_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": "你是專業的面試官，擅長評估面試回答。請用繁體中文，只回傳 JSON。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.5,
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

            evaluation = json.loads(result_text)
            return evaluation

        except Exception as e:
            print(f"評估失敗：{e}")
            return None

    def print_evaluation(self, evaluation):
        """輸出評估結果"""
        print("\n" + "=" * 70)
        print("回答評估")
        print("=" * 70)

        print(f"\n評分：{evaluation['評分']}/10")

        print("\n【優點】")
        for i, point in enumerate(evaluation['優點'], 1):
            print(f"  {i}. {point}")

        print("\n【改進建議】")
        for i, point in enumerate(evaluation['改進建議'], 1):
            print(f"  {i}. {point}")

        print(f"\n【建議方向】\n  {evaluation['建議方向']}")

        print("\n" + "=" * 70)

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

        # 儲存練習紀錄
        log_file = "../output/practice_log.json"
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

        # 步驟2：OCR 提取
        resume_text = self.extract_resume(resume_path)
        if not resume_text:
            return

        # 步驟3：判斷職業
        suggested_career = self.infer_career(resume_text)

        # 步驟4：確認職業
        final_career = self.confirm_career(suggested_career)

        # 查找職業資料
        career_data = self.find_career_data(final_career)

        if career_data:
            print(f"在資料庫中找到職業：{career_data['職業名稱']}")
            print(f"科系：{career_data['科系名稱']}")
            print(f"學院：{career_data['學院名稱']}\n")
        else:
            print(f"資料庫中未找到「{final_career}」，將使用通用模式\n")

        # 步驟5：生成個人化問題
        questions_data = self.generate_personalized_questions(
            resume_text, final_career, career_data
        )

        if not questions_data:
            return

        # 步驟6：生成報告（不顯示）
        report = self.generate_report(
            resume_text, final_career, questions_data, career_data
        )

        # 步驟7：直接開始面試
        self.practice_mode(report)


def main():
    """主程式"""
    system = InterviewPrepSystem()
    system.run()


if __name__ == "__main__":
    main()
