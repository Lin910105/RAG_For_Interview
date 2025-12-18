"""
完整的104升學就業地圖爬蟲（支援登入）
爬取國立宜蘭大學各學院、科系、職業出路資料
"""

import json
import time
import os
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.keys import Keys
from selenium.common.exceptions import TimeoutException, NoSuchElementException
from webdriver_manager.chrome import ChromeDriverManager
from bs4 import BeautifulSoup
import re


class NIU104Scraper:
    """國立宜蘭大學104升學就業地圖爬蟲"""

    def __init__(self, phone_number=None, password=None):
        """
        初始化爬蟲

        Args:
            phone_number: 104手機號碼
            password: 104密碼
        """
        self.driver = None
        self.phone_number = phone_number
        self.password = password
        self.is_logged_in = False

        # 學校資訊
        self.school_id = "5029000000"
        self.school_url = f"https://guide.104.com.tw/career/school/{self.school_id}/"

    def setup_driver(self, headless=False):
        """設定 Chrome WebDriver"""
        print("正在設定瀏覽器...")
        chrome_options = Options()
        if headless:
            chrome_options.add_argument('--headless')
        chrome_options.add_argument('--no-sandbox')
        chrome_options.add_argument('--disable-dev-shm-usage')
        chrome_options.add_argument('--disable-gpu')
        chrome_options.add_argument('--window-size=1920,1080')
        chrome_options.add_argument('user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36')

        service = Service(ChromeDriverManager().install())
        self.driver = webdriver.Chrome(service=service, options=chrome_options)
        self.driver.implicitly_wait(10)
        print("瀏覽器設定完成\n")

    def login_104(self):
        """登入104網站"""
        if not self.phone_number or not self.password:
            print("未提供登入資訊，將以訪客身份爬取\n")
            return False

        try:
            print("=== 開始登入104 ===\n")

            # 訪問學校頁面
            self.driver.get(self.school_url)
            time.sleep(2)

            # 查找登入按鈕
            try:
                login_button = WebDriverWait(self.driver, 5).until(
                    EC.presence_of_element_located((By.XPATH, "//*[contains(text(), '登入') or contains(text(), '登錄')]"))
                )
                print("找到登入按鈕，準備點擊...")
                login_button.click()
                time.sleep(2)

            except TimeoutException:
                print("未找到登入按鈕，嘗試直接訪問登入頁面...")
                login_url = "https://career-idc.104.com.tw/auth/login"
                self.driver.get(login_url)
                time.sleep(2)

            # 輸入手機號碼
            print(f"輸入手機號碼: {self.phone_number[:3]}****{self.phone_number[-3:]}")
            try:
                phone_input = WebDriverWait(self.driver, 10).until(
                    EC.presence_of_element_located((By.NAME, "account"))
                )
                phone_input.clear()
                phone_input.send_keys(self.phone_number)
                time.sleep(1)

            except:
                # 嘗試其他可能的輸入框 ID
                try:
                    phone_input = self.driver.find_element(By.ID, "account")
                    phone_input.clear()
                    phone_input.send_keys(self.phone_number)
                except:
                    print("無法找到手機號碼輸入框")
                    return False

            # 輸入密碼
            print("輸入密碼...")
            try:
                password_input = self.driver.find_element(By.NAME, "password")
                password_input.clear()
                password_input.send_keys(self.password)
                time.sleep(1)

            except:
                try:
                    password_input = self.driver.find_element(By.ID, "password")
                    password_input.clear()
                    password_input.send_keys(self.password)
                except:
                    print("無法找到密碼輸入框")
                    return False

            # 點擊登入按鈕
            print("點擊登入按鈕...")
            try:
                submit_button = self.driver.find_element(By.XPATH, "//button[@type='submit' or contains(text(), '登入')]")
                submit_button.click()

            except:
                # 嘗試按 Enter 鍵
                password_input.send_keys(Keys.RETURN)

            # 等待登入完成
            time.sleep(5)

            # 驗證是否登入成功
            current_url = self.driver.current_url
            if 'login' not in current_url.lower():
                print("[成功] 登入成功！\n")
                self.is_logged_in = True
                return True
            else:
                print("[失敗] 登入失敗，請檢查帳號密碼\n")
                return False

        except Exception as e:
            print(f"登入時發生錯誤: {e}\n")
            return False

    def get_colleges_and_departments(self):
        """
        獲取學院和科系結構

        Returns:
            dict: 學院和科系的對應關係
        """
        print("=== 獲取學院和科系結構 ===\n")

        try:
            self.driver.get(self.school_url)
            time.sleep(3)

            html = self.driver.page_source
            soup = BeautifulSoup(html, 'html.parser')

            # 查找 SectionMajor 區域
            section_major = soup.find(class_='SectionMajor')

            if not section_major:
                print("找不到 SectionMajor 區域")
                return {}

            # 提取所有科系連結
            departments = []
            links = section_major.find_all('a', href=True)

            for link in links:
                href = link.get('href')
                text = link.get_text(strip=True)

                if text and href and 'schoolMajor' in href:
                    # 提取科系ID
                    match = re.search(r'/schoolMajor/\d+/(\d+)/', href)
                    dept_id = match.group(1) if match else None

                    departments.append({
                        '科系名稱': text,
                        '科系ID': dept_id,
                        '連結': f"https://guide.104.com.tw{href}" if href.startswith('/') else href
                    })

            print(f"找到 {len(departments)} 個科系\n")

            # 根據科系名稱推斷學院
            colleges_structure = self._infer_colleges(departments)

            return colleges_structure

        except Exception as e:
            print(f"獲取學院結構時發生錯誤: {e}")
            return {}

    def _infer_colleges(self, departments):
        """根據科系名稱推斷所屬學院"""

        # 定義學院分類規則
        college_rules = {
            '生物資源學院': ['森林', '園藝', '食品', '生物技術', '動物'],
            '工學院': ['機電', '電機', '電子', '資訊', '化學工程', '材料', '環境工程', '土木', '機械'],
            '人文及管理學院': ['外國語', '應用經濟', '管理', '休閒產業', '健康促進']
        }

        colleges = {}

        for dept in departments:
            dept_name = dept['科系名稱']
            assigned = False

            # 根據規則分配學院
            for college_name, keywords in college_rules.items():
                if any(keyword in dept_name for keyword in keywords):
                    if college_name not in colleges:
                        colleges[college_name] = []
                    colleges[college_name].append(dept)
                    assigned = True
                    break

            # 如果沒有匹配，放到"其他"
            if not assigned:
                if '其他' not in colleges:
                    colleges['其他'] = []
                colleges['其他'].append(dept)

        return colleges

    def get_career_details(self, dept_url):
        """
        獲取科系的詳細職業資料

        Args:
            dept_url: 科系詳細頁面URL

        Returns:
            dict: 職業詳細資料
        """
        try:
            self.driver.get(dept_url)
            time.sleep(3)

            html = self.driver.page_source
            soup = BeautifulSoup(html, 'html.parser')

            career_data = {
                "就業率": None,
                "升學率": None,
                "職業列表": []
            }

            # 提取文字內容
            text = soup.get_text()
            lines = [line.strip() for line in text.splitlines() if line.strip()]

            # 提取就業率和升學率
            for line in lines:
                match = re.search(r'(\d+)%去就業', line)
                if match:
                    career_data["就業率"] = f"{match.group(1)}%"

                match = re.search(r'(\d+)%去升學', line)
                if match:
                    career_data["升學率"] = f"{match.group(1)}%"

            # 如果已登入，嘗試提取詳細職業資料
            if self.is_logged_in:
                # 查找職業列表
                try:
                    # 嘗試找到職業相關的表格或列表
                    job_elements = self.driver.find_elements(By.XPATH,
                        "//*[contains(@class, 'job') or contains(@class, 'career') or contains(@class, 'occupation')]")

                    for elem in job_elements:
                        try:
                            text = elem.text.strip()
                            if text and len(text) > 2 and len(text) < 100:
                                # 檢查是否包含職業相關關鍵字
                                if any(kw in text for kw in ['工程師', '專員', '技術', '管理', '設計', '助理']):
                                    career_data["職業列表"].append(text)
                        except:
                            pass

                except Exception as e:
                    print(f"    提取職業列表時發生錯誤: {e}")

            return career_data

        except Exception as e:
            print(f"    獲取職業詳細資料時發生錯誤: {e}")
            return None

    def scrape_all(self):
        """爬取完整的學院、科系、職業資料"""

        result = {
            "學校名稱": "國立宜蘭大學",
            "學校ID": self.school_id,
            "爬取時間": time.strftime("%Y-%m-%d %H:%M:%S"),
            "是否已登入": self.is_logged_in,
            "學院": []
        }

        try:
            # 設定瀏覽器
            self.setup_driver(headless=False)

            # 登入
            if self.phone_number and self.password:
                login_success = self.login_104()
                if login_success:
                    print("繼續爬取資料...")
                    time.sleep(2)
                else:
                    print("登入失敗，將以訪客模式繼續...")

            # 獲取學院和科系結構
            colleges_structure = self.get_colleges_and_departments()

            # 爬取每個學院的科系資料
            for college_name, departments in colleges_structure.items():
                print(f"\n=== 處理 {college_name} ===")
                print(f"共有 {len(departments)} 個科系\n")

                college_data = {
                    "學院名稱": college_name,
                    "科系數量": len(departments),
                    "科系列表": []
                }

                for i, dept in enumerate(departments, 1):
                    print(f"  [{i}/{len(departments)}] {dept['科系名稱']}")

                    # 獲取職業詳細資料
                    career_details = self.get_career_details(dept['連結'])

                    dept_data = {
                        "科系名稱": dept['科系名稱'],
                        "科系ID": dept['科系ID'],
                        "科系網址": dept['連結'],
                        "就業率": career_details.get("就業率") if career_details else None,
                        "升學率": career_details.get("升學率") if career_details else None,
                        "職業出路": career_details.get("職業列表", []) if career_details else []
                    }

                    college_data["科系列表"].append(dept_data)
                    time.sleep(2)  # 避免請求過快

                result["學院"].append(college_data)

        except KeyboardInterrupt:
            print("\n\n使用者中斷爬取")

        except Exception as e:
            print(f"\n爬取過程發生錯誤: {e}")

        finally:
            if self.driver:
                print("\n正在關閉瀏覽器...")
                time.sleep(2)
                self.driver.quit()

        return result

    def save_result(self, data, filename="niu_complete_data.json"):
        """保存結果"""
        output_path = f"../output/{filename}"

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"\n" + "=" * 60)
        print("爬取完成！")
        print("=" * 60)
        print(f"結果已保存至: {output_path}")
        print("=" * 60)


def main():
    """主程式"""
    print("=" * 60)
    print("104升學就業地圖完整爬蟲 - 國立宜蘭大學")
    print("=" * 60)
    print()

    # 輸入登入資訊
    phone = input("請輸入104手機號碼: ").strip()
    password = input("請輸入104密碼: ").strip()

    if not phone or not password:
        print("\n未提供登入資訊，將以訪客模式爬取（資料可能不完整）")
        response = input("是否繼續? (y/n): ")
        if response.lower() != 'y':
            print("取消爬取")
            return

    # 建立爬蟲
    scraper = NIU104Scraper(phone_number=phone, password=password)

    # 爬取資料
    data = scraper.scrape_all()

    # 保存結果
    scraper.save_result(data)


if __name__ == "__main__":
    main()
