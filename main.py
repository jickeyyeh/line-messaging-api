import os
import requests
import pandas as pd
from datetime import datetime
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from google import genai

# --- 1. 環境變數設定 ---
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
LINE_CHANNEL_ACCESS_TOKEN = os.getenv("LINE_CHANNEL_ACCESS_TOKEN")
LINE_USER_ID = os.getenv("LINE_USER_ID")  # 可選：指定發送對象（個人/群組）
TARGET_URL = "https://histock.tw/stock/public.aspx"

model_name = "gemini-2.5-flash"
client = genai.Client(api_key=GEMINI_API_KEY)


def get_histock_data():
    headers = {
        'User-Agent': (
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
            'AppleWebKit/537.36 (KHTML, like Gecko) '
            'Chrome/122.0.0.0 Safari/537.36'
        )
    }

    try:
        response = requests.get(TARGET_URL, headers=headers, timeout=(10, 45))
        response.encoding = 'utf-8'

        soup = BeautifulSoup(response.text, 'html.parser')
        table = soup.find('table', {'id': 'CPHB1_gv'})

        if not table:
            print("❌ 找不到申購表格")
            return None

        headers_row = table.find('tr')
        col_names = [th.get_text(strip=True) for th in headers_row.find_all('th')]
        print(f"📋 原始欄位: {col_names}")

        rows = []
        for tr in table.find_all('tr')[1:]:
            cells = tr.find_all('td')
            if not cells:
                continue
            row = [td.get_text(strip=True) for td in cells]
            rows.append(row)

        df = pd.DataFrame(rows, columns=col_names)
        print(f"📊 原始列數: {len(df)}")

        note_col = next((c for c in df.columns if '備註' in c), None)
        if note_col:
            df[note_col] = df[note_col].fillna('')
            before = len(df)
            df = df[~df[note_col].str.contains('已截止')]
            print(f"✅ 過濾已截止: {before} 列 → {len(df)} 列")

        to_drop_keywords = ['撥券日期', '申購張數', '總合格件', '中籤率']
        cols_to_remove = [
            col for col in df.columns
            if any(key in col for key in to_drop_keywords)
        ]
        df = df.drop(columns=cols_to_remove)

        rename_map = {
            '抽籤日期':    '抽籤日期',
            '股票代號 名稱': '股票代號名稱',
            '發行市場':    '發行市場',
            '申購期間':    '申購期間',
            '承銷張數':    '承銷張數',
            '承銷價':      '承銷價',
            '市價':        '市價',
            '獲利':        '獲利',
            '報酬率(%)':   '報酬率',
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

        desired_cols = ['抽籤日期', '股票代號名稱', '發行市場', '申購期間',
                        '承銷張數', '承銷價', '市價', '獲利', '報酬率']
        final_cols = [c for c in desired_cols if c in df.columns]
        df = df[final_cols]

        print(f"\n📊 最終結果 ({len(df)} 列):")
        print(df.to_string(index=False))
        return df

    except Exception as e:
        print(f"❌ 發生錯誤: {e}")
        import traceback
        traceback.print_exc()
        return None


def build_message(df, client):
    """產生要發送的訊息文字"""
    if df is None or df.empty:
        return "今日無符合條件（未截止）的申購項目。"

    data_text = df.to_string(index=False)
    prompt = f"""
你是一位台股分析助手。請根據以下過濾後的申購資料撰寫簡短報告：

{data_text}

要求：
1. 標題為「📈 最新可參與申購股票」
2. 每個項目清楚列出：股票名稱、申購期間、承銷價、目前市價、預估獲利、獲利幾%、承銷張數、抽籤日期
3. 若獲利豐厚（報酬率超過 50%）請加註 🔥
4. 內容簡潔，適合手機閱讀
"""
    print("🤖 Gemini 正在整理資料...")
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt
        )
        return response.text if getattr(response, "text", None) else "Gemini 沒有返回可用文字內容。"
    except Exception as e:
        print(f"  Gemini 失敗，改用純文字: {e}")
        now = datetime.now().strftime("%Y/%m/%d    %H:%M:%S")  # ← 新增
        lines = [now, "📈 最新可參與申購股票\n" + "─" * 40]  # ← 修改
        for _, row in df.iterrows():
            hot = " 🔥" if float(row.get("報酬率", 0) or 0) > 50 else ""
            lines.append(
                f"【{row.get('股票代號名稱', '')}】{row.get('發行市場', '')}{hot}\n"
                f"  申購期間：{row.get('申購期間', '')}\n"
                f"  承銷價：{row.get('承銷價', '')}　市價：{row.get('市價', '')}\n"
                f"  獲利：{row.get('獲利', '')}　報酬率：{row.get('報酬率', '')}%\n"
                f"  承銷張數：{row.get('承銷張數', '')}\n"
                f"  抽籤日期：{row.get('抽籤日期', '')}"
            )
            lines.append("─" * 40)
        return "\n".join(lines)


def send_line_message(message: str):
    """
    透過 LINE Messaging API 發送訊息。
    - 若有設定 LINE_USER_ID → push message（發給指定用戶/群組）
    - 若無設定 LINE_USER_ID → broadcast（發給所有好友）
    """
    if not LINE_CHANNEL_ACCESS_TOKEN:
        print("⚠️  未設定 LINE_CHANNEL_ACCESS_TOKEN，跳過發送")
        return

    headers = {
        "Authorization": f"Bearer {LINE_CHANNEL_ACCESS_TOKEN}",
        "Content-Type": "application/json"
    }

    # LINE 單則訊息最多 5000 字，超過要切割
    MAX_LEN = 4900
    chunks = [message[i:i + MAX_LEN] for i in range(0, len(message), MAX_LEN)]

    for idx, chunk in enumerate(chunks, 1):
        payload_messages = [{"type": "text", "text": chunk}]

        if LINE_USER_ID:
            # Push message：發給特定 userId / groupId / roomId
            url = "https://api.line.me/v2/bot/message/push"
            payload = {
                "to": LINE_USER_ID,
                "messages": payload_messages
            }
        else:
            # Broadcast：發給所有已加好友的用戶
            url = "https://api.line.me/v2/bot/message/broadcast"
            payload = {"messages": payload_messages}

        try:
            r = requests.post(url, headers=headers, json=payload, timeout=10)
            if r.status_code == 200:
                print(f"✅ LINE 發送成功（第 {idx}/{len(chunks)} 段）")
            else:
                print(f"⚠️  LINE 發送失敗（第 {idx} 段）: {r.status_code} - {r.text}")
        except Exception as e:
            print(f"❌ LINE 發送例外（第 {idx} 段）: {e}")


if __name__ == "__main__":
    df_result = get_histock_data()
    message = build_message(df_result, client)

    print("\n--- 準備發送的內容 ---")
    print(message)

    send_line_message(message)
