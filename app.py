import os
import re
import io
import json
import time
import random
import zipfile
from datetime import datetime
import streamlit as st
from PIL import Image, ImageEnhance, ImageOps, ExifTags
import pandas as pd
from google import genai
from google.genai import types
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseUpload, MediaIoBaseDownload

# ================= 頁面與 macOS 質感樣式設定 =================
st.set_page_config(
    page_title="管道工程施工照片 AI 雲端分類與校正平台",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background-color: #F5F5F7; color: #1D1D1F; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .mac-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E5EA;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .version-badge {
        display: inline-block;
        background-color: #E6F7ED;
        color: #1D7A3A;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.85rem;
    }
    .cloud-badge {
        display: inline-block;
        background-color: #E8F2FF;
        color: #007AFF;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

MATERIAL_CLASSES = ["原貌", "裸管", "鋁箔(內)", "岩棉層", "積層鋁箔(外)", "新鐵皮"]

SYSTEM_STRUCTURE = {
    "系統1_內外覆材更新": {
        "拆除": ["施工前-原貌", "施工後-裸管"],
        "包覆": ["施工前-裸管", "施工中-鋁箔(內)", "施工中-岩棉", "施工中-積層鋁箔(外)", "施工後-鐵皮"]
    },
    "系統2_外覆材更新": {
        "拆除": ["施工前-原貌", "施工後-有岩棉層"],
        "包覆": ["施工前-有岩棉層", "施工中-積層鋁箔(外)", "施工後-鐵皮"]
    }
}

STAGE_TO_MATERIAL = {
    "施工前-原貌": "原貌",
    "施工後-裸管": "裸管",
    "施工前-裸管": "裸管",
    "施工中-鋁箔(內)": "鋁箔(內)",
    "施工中-岩棉": "岩棉層",
    "施工後-有岩棉層": "岩棉層",
    "施工前-有岩棉層": "岩棉層",
    "施工中-積層鋁箔(外)": "積層鋁箔(外)",
    "施工後-鐵皮": "新鐵皮"
}

LOCAL_CACHE_DIR = "cloud_calibration_cache"
LOCAL_CAL_FILE = os.path.join(LOCAL_CACHE_DIR, "model_calibration.json")
os.makedirs(LOCAL_CACHE_DIR, exist_ok=True)


# ================= Google Drive 雲端模型記憶庫引擎 =================
class CloudCalibrationStore:
    """透過 Google Drive API 永久儲存並跨裝置同步 model_calibration.json 與校正樣本圖"""

    def __init__(self):
        self.drive_service = None
        self.folder_id = None
        self.enabled = False
        self._init_drive()

    def _init_drive(self):
        try:
            if "gcp_service_account" in st.secrets and "gdrive_folder_id" in st.secrets:
                creds_dict = dict(st.secrets["gcp_service_account"])
                creds = service_account.Credentials.from_service_account_info(
                    creds_dict,
                    scopes=["https://www.googleapis.com/auth/drive"]
                )
                self.drive_service = build("drive", "v3", credentials=creds)
                self.folder_id = st.secrets["gdrive_folder_id"]
                self.enabled = True
        except Exception as e:
            st.sidebar.warning(f"雲端硬碟同步未啟用（目前使用工作階段暫存）：{e}")

    def _find_file_id(self, filename):
        if not self.enabled:
            return None
        query = f"name='{filename}' and '{self.folder_id}' in parents and trashed=false"
        res = self.drive_service.files().list(q=query, fields="files(id, name)").execute()
        files = res.get("files", [])
        return files[0]["id"] if files else None

    def load_calibration(self):
        default_data = {
            "version": 1,
            "last_updated": "尚未訓練校正",
            "custom_rules": (
                "1. 手寫板上的數字 2 常寫得像 > 或 z，請依據上下文修正。\n"
                "2. 若牌面未寫 8 碼案號，僅寫設備平台、區域、樓層與管徑，請完整抄錄所有文字。"
            ),
            "samples": []
        }

        if self.enabled:
            try:
                file_id = self._find_file_id("model_calibration.json")
                if file_id:
                    req = self.drive_service.files().get_media(fileId=file_id)
                    buf = io.BytesIO()
                    downloader = MediaIoBaseDownload(buf, req)
                    done = False
                    while not done:
                        _, done = downloader.next_chunk()
                    data = json.loads(buf.getvalue().decode("utf-8"))
                    # 同步下載雲端基準樣本圖至本機快取
                    for s in data.get("samples", []):
                        drive_img_id = s.get("drive_file_id")
                        local_p = os.path.join(LOCAL_CACHE_DIR, s.get("local_filename", ""))
                        if drive_img_id and not os.path.exists(local_p):
                            self.download_binary_file(drive_img_id, local_p)
                        s["image_path"] = local_p
                    with open(LOCAL_CAL_FILE, "w", encoding="utf-8") as f:
                        json.dump(data, f, ensure_ascii=False, indent=2)
                    return data
            except Exception:
                pass

        if os.path.exists(LOCAL_CAL_FILE):
            try:
                with open(LOCAL_CAL_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass

        return default_data

    def upload_sample_image(self, image_bytes, filename):
        local_path = os.path.join(LOCAL_CACHE_DIR, filename)
        with open(local_path, "wb") as f:
            f.write(image_bytes)

        drive_file_id = ""
        if self.enabled:
            try:
                file_metadata = {"name": filename, "parents": [self.folder_id]}
                media = MediaIoBaseUpload(io.BytesIO(image_bytes), mimetype="image/jpeg", resumable=True)
                created = self.drive_service.files().create(body=file_metadata, media_body=media, fields="id").execute()
                drive_file_id = created.get("id", "")
            except Exception:
                pass
        return local_path, drive_file_id

    def download_binary_file(self, file_id, dst_path):
        try:
            req = self.drive_service.files().get_media(fileId=file_id)
            buf = io.BytesIO()
            downloader = MediaIoBaseDownload(buf, req)
            done = False
            while not done:
                _, done = downloader.next_chunk()
            with open(dst_path, "wb") as f:
                f.write(buf.getvalue())
        except Exception:
            pass

    def save_calibration(self, data):
        with open(LOCAL_CAL_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        if self.enabled:
            try:
                json_bytes = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
                media = MediaIoBaseUpload(io.BytesIO(json_bytes), mimetype="application/json", resumable=True)
                existing_id = self._find_file_id("model_calibration.json")
                if existing_id:
                    self.drive_service.files().update(fileId=existing_id, media_body=media).execute()
                else:
                    meta = {"name": "model_calibration.json", "parents": [self.folder_id]}
                    self.drive_service.files().create(body=meta, media_body=media, fields="id").execute()
            except Exception as e:
                st.error(f"雲端同步寫入失敗：{e}")


# ================= 工具與 AI 核心函式 =================
def sanitize_folder_name(text):
    if not text or str(text).lower() in ("null", "none", "nan"):
        return ""
    s = str(text).strip()
    s = s.replace('"', '吋').replace('”', '吋').replace('“', '吋')
    s = re.sub(r'[\\/:*?<>\|\r\n\t]+', '-', s)
    s = re.sub(r'\s+', '-', s)
    s = re.sub(r'-+', '-', s).strip('-')
    return s


def get_exif_datetime_from_bytes(img_bytes):
    try:
        with Image.open(io.BytesIO(img_bytes)) as img:
            exif = img._getexif()
            if exif:
                for tag_id, value in exif.items():
                    tag = ExifTags.TAGS.get(tag_id, tag_id)
                    if tag == "DateTimeOriginal":
                        return datetime.strptime(value, "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    return datetime.now()


def resize_image_to_bytes(img_bytes, width, height):
    with Image.open(io.BytesIO(img_bytes)) as img:
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        resized = img.resize((width, height), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        resized.save(out, "JPEG", quality=85, optimize=True)
        return out.getvalue()


def build_calibrated_contents(target_img, calibration_data):
    custom_rules = calibration_data.get("custom_rules", "")
    samples = calibration_data.get("samples", [])

    prompt_header = f"""
    你是一位專業的管道保溫工程品管人員。請檢視最後一張「待辨識工地照片」並回傳 JSON 格式資料。
    
    【現場持續校正特別規則】
    {custom_rules}
    """
    contents = [prompt_header]

    # 平衡掛載 6 大材質最新基準樣本（縮圖 512px 加速傳輸並防 503）
    balanced_samples = []
    for mat in MATERIAL_CLASSES:
        candidates = [s for s in samples if s.get("material_state") == mat and os.path.exists(s.get("image_path", ""))]
        if candidates:
            balanced_samples.append(candidates[-1])

    if balanced_samples:
        contents.append("\n【以下為各材質類別的校正基準參考範例，請比對其材質外觀與牌面判讀標準】")
        for idx, s in enumerate(balanced_samples, 1):
            try:
                with Image.open(s["image_path"]) as raw_ref:
                    ref_img = raw_ref.copy()
                    if ref_img.mode in ("RGBA", "P"):
                        ref_img = ref_img.convert("RGB")
                    ref_img.thumbnail((512, 512), Image.Resampling.LANCZOS)
                contents.append(f"基準範例 {idx} ➔ 正確材質：{s['material_state']} | 標籤：{s['board_text']} | 特徵：{s['note']}")
                contents.append(ref_img)
            except Exception:
                pass

    prompt_footer = """
    【現在請分析以下這張「待辨識照片」，並回傳嚴格 JSON】
    1. 無差別讀取手持金屬牌上的「所有文字」(raw_board_text)：
       - 完整抄錄牌面上所有中文、英文、數字、符號，不同行之間用 "-" 連接（簡體轉繁體，如 区 ➔ 區）。
       - 只有在完全沒有牌子、或整塊牌子反光/模糊到完全看不見任何字時，才填 null。
    2. 嘗試拆解標準欄位（若牌子沒有寫標準格式，請填 null，不要硬湊）：
       - project_id (案號)：標準為 8 碼英數字（如 9CFK30MN），或明確的案號簡寫（如 30MN）。
       - location (地點)：標準為「段號-柱號-樓層-方位管線」（如 R4-90-3F-N3）。
       - watermark_date (照片右下角紅字日期時間)：例如 "2025/05/03" 或 "2026/11/12 16:22"，若無請填 null。
    3. 判斷畫面中主要施工管線的「外觀材質狀態」(material_state)，只能從以下 7 個選項中擇一：
       - "原貌"、"裸管"、"鋁箔(內)"、"岩棉層"、"積層鋁箔(外)"、"新鐵皮"、"無法判斷"

    請嚴格只輸出 JSON：
    {
      "raw_board_text": "完整牌面文字或null",
      "project_id": "標準案號或null",
      "location": "標準地點或null",
      "watermark_date": "日期字串或null",
      "material_state": "上述7個選項之一",
      "confidence": "高/中/低",
      "note": "異常備註，正常則留空"
    }
    """
    contents.append(prompt_footer)
    contents.append(target_img)
    return contents


def analyze_photo_bytes(client, img_bytes, calibration_data, status_placeholder=None):
    with Image.open(io.BytesIO(img_bytes)) as orig_img:
        api_img = orig_img.copy()
        if api_img.mode in ("RGBA", "P"):
            api_img = api_img.convert("RGB")
        api_img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

        contents = build_calibrated_contents(api_img, calibration_data)

        max_retries = 3
        for attempt in range(1, max_retries + 1):
            try:
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1
                    )
                )
                return json.loads(response.text)
            except Exception as e:
                err_str = str(e)
                if ("503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str) and attempt < max_retries:
                    wait_sec = 3 * attempt
                    if status_placeholder:
                        status_placeholder.info(f"⏳ 雲端模型暫時忙碌 (503/429)，等待 {wait_sec} 秒後自動重試（第 {attempt} 次）...")
                    time.sleep(wait_sec)
                else:
                    raise e


# ================= 初始化雲端狀態 =================
if "cloud_store" not in st.session_state:
    st.session_state.cloud_store = CloudCalibrationStore()
if "calibration_data" not in st.session_state:
    st.session_state.calibration_data = st.session_state.cloud_store.load_calibration()
if "last_batch_results" not in st.session_state:
    st.session_state.last_batch_results = []

cal_data = st.session_state.calibration_data
store = st.session_state.cloud_store

# ================= 側邊欄：雲端連線與全域設定 =================
with st.sidebar:
    st.markdown("### ☁️ 雲端連線與參數設定")
    default_api_key = st.secrets.get("GEMINI_API_KEY", "") if "GEMINI_API_KEY" in st.secrets else ""
    api_key = st.text_input("Gemini API Key", value=default_api_key, type="password", help="可設定於 Streamlit Secrets 免重複輸入")

    if store.enabled:
        st.success("✅ Google Drive 雲端模型記憶已連線（跨裝置自動同步）")
    else:
        st.warning("⚠️ 尚未設定 Google Drive Secrets，目前僅暫存於本次瀏覽器工作階段")

    st.divider()
    st.markdown("### 🖼️ Excel 專用縮圖設定")
    enable_resize = st.checkbox("同步產出 Excel 輕量化小圖", value=True)
    col_w, col_h = st.columns(2)
    with col_w:
        target_w = st.number_input("寬度 (px)", min_value=50, max_value=2000, value=400, step=10)
    with col_h:
        target_h = st.number_input("高度 (px)", min_value=50, max_value=2000, value=300, step=10)

    st.divider()
    st.markdown("""
    **系統 1 & 2 自動分類結構：**
    - **系統 1（內外覆材）**：原貌 ➔ 裸管 ➔ 鋁箔(內) ➔ 岩棉 ➔ 積層鋁箔(外) ➔ 鐵皮
    - **系統 2（外覆材）**：原貌 ➔ 有岩棉層 ➔ 積層鋁箔(外) ➔ 鐵皮
    """)

# ================= 頂部標題列 =================
head_col1, head_col2 = st.columns([3, 2])
with head_col1:
    st.markdown("## 🏗️ 管道工程施工照片 AI 雲端分類平台")
with head_col2:
    st.markdown(
        f"<div style='text-align:right; padding-top:12px;'>"
        f"<span class='cloud-badge'>☁️ Cloud Web Edition</span> &nbsp;"
        f"<span class='version-badge'>目前模型校正版本：v{cal_data['version']}（{len(cal_data['samples'])} 筆樣本）</span>"
        f"</div>",
        unsafe_allow_html=True
    )

# ================= 三大功能分頁 =================
tab1, tab2, tab3 = st.tabs([
    "1. 日常照片自動歸檔與打包下載",
    "2. 影像資料擴增工具箱 (Data Augmentation)",
    "3. 錯誤照片線上修正與雲端模型持續訓練"
])

# ------------------------------------------------------------------
# 分頁 1：日常照片上傳、AI 分類、線上即時修正預覽與 ZIP 下載
# ------------------------------------------------------------------
with tab1:
    st.markdown("<div class='mac-card'>", unsafe_allow_html=True)
    st.markdown("#### 📤 上傳每日工地施工照片（支援手機／電腦多選拖曳上傳）")
    uploaded_files = st.file_uploader(
        "請選取或拖曳工地現場照片（JPG / PNG）",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )

    if uploaded_files:
        st.info(f"已選取 **{len(uploaded_files)}** 張照片，準備就緒。")
        if st.button("▶ 開始執行雲端 AI 自動分類與縮圖", type="primary"):
            if not api_key:
                st.error("請先在左側邊欄輸入 Gemini API Key！")
            else:
                client = genai.Client(api_key=api_key)
                prog_bar = st.progress(0)
                status_box = st.empty()
                records = []

                for idx, up_file in enumerate(uploaded_files, 1):
                    raw_bytes = up_file.getvalue()
                    exif_dt = get_exif_datetime_from_bytes(raw_bytes)
                    status_box.info(f"🔍 正在分析第 {idx}/{len(uploaded_files)} 張：{up_file.name} ...")

                    try:
                        ai_res = analyze_photo_bytes(client, raw_bytes, cal_data, status_box)
                        raw_board = sanitize_folder_name(ai_res.get("raw_board_text"))
                        raw_proj = sanitize_folder_name(ai_res.get("project_id")).replace("-", "").upper()
                        raw_loc = sanitize_folder_name(ai_res.get("location")).upper()
                        mat = ai_res.get("material_state", "無法判斷")
                        note = ai_res.get("note", "")

                        wm_str = ai_res.get("watermark_date")
                        sort_dt = exif_dt
                        if wm_str:
                            for fmt in ("%Y/%m/%d %H:%M", "%Y/%m/%d"):
                                try:
                                    sort_dt = datetime.strptime(wm_str.strip(), fmt)
                                    break
                                except ValueError:
                                    pass

                        records.append({
                            "filename": up_file.name,
                            "bytes": raw_bytes,
                            "raw_board": raw_board,
                            "raw_proj": raw_proj,
                            "raw_loc": raw_loc,
                            "material_state": mat,
                            "sort_dt": sort_dt,
                            "note": note
                        })
                        time.sleep(1.0)
                    except Exception as e:
                        records.append({
                            "filename": up_file.name,
                            "bytes": raw_bytes,
                            "raw_board": "",
                            "raw_proj": "",
                            "raw_loc": "",
                            "material_state": "錯誤",
                            "sort_dt": exif_dt,
                            "note": str(e)
                        })

                    prog_bar.progress(idx / len(uploaded_files))

                # 字典補全與系統階段推演
                df = pd.DataFrame(records)
                known_projs = set(df[df["raw_proj"].str.match(r'^[A-Z0-9]{8}$', na=False)]["raw_proj"].unique())
                known_locs = set(df[df["raw_loc"].str.count('-') >= 3]["raw_loc"].unique())

                def resolve_abbr(val, candidates):
                    if not val:
                        return ""
                    if val in candidates:
                        return val
                    matches = [c for c in candidates if val in c]
                    return matches[0] if len(matches) == 1 else val

                processed_items = []
                for idx, row in df.iterrows():
                    if not row["raw_board"] or row["material_state"] in ("無法判斷", "錯誤"):
                        processed_items.append({
                            "檔名": row["filename"],
                            "處理狀態": "待人工確認",
                            "案號": "",
                            "地點或牌面": row["raw_board"],
                            "系統別": "",
                            "作業階段": "",
                            "施工階段": row["material_state"],
                            "材質標籤": row["material_state"],
                            "完整路徑": "00_待人工確認",
                            "拍攝時間": row["sort_dt"].strftime("%Y-%m-%d %H:%M"),
                            "bytes": row["bytes"]
                        })
                    else:
                        p = resolve_abbr(row["raw_proj"], known_projs)
                        l = resolve_abbr(row["raw_loc"], known_locs)
                        g_key = f"STD|{p}|{l}" if (p and l) else f"RAW|牌面_{row['raw_board']}"
                        base_rel = f"{p}/{l}" if (p and l) else f"牌面_{row['raw_board']}"
                        processed_items.append({
                            "檔名": row["filename"],
                            "處理狀態": "自動歸檔",
                            "案號": p,
                            "地點或牌面": l if (p and l) else row["raw_board"],
                            "group_key": g_key,
                            "base_rel": base_rel,
                            "材質標籤": row["material_state"],
                            "sort_dt": row["sort_dt"],
                            "bytes": row["bytes"]
                        })

                # 針對自動歸檔群組進行系統 1/2 與拆除/包覆推演
                final_results = [x for x in processed_items if x["處理狀態"] == "待人工確認"]
                auto_list = [x for x in processed_items if x["處理狀態"] == "自動歸檔"]

                if auto_list:
                    auto_df = pd.DataFrame(auto_list).sort_values(by=["group_key", "sort_dt"])
                    for g_key, group in auto_df.groupby("group_key"):
                        base_rel = group.iloc[0]["base_rel"]
                        materials = list(group["材質標籤"])
                        is_sys1 = ("裸管" in materials) or ("鋁箔(內)" in materials)
                        sys_folder = "系統1_內外覆材更新" if is_sys1 else "系統2_外覆材更新"
                        seen_removal_end = False

                        for _, r in group.iterrows():
                            mat = r["材質標籤"]
                            sub_phase, stage_folder = "", ""
                            if is_sys1:
                                if mat == "原貌":
                                    sub_phase, stage_folder = "拆除", "施工前-原貌"
                                elif mat == "裸管":
                                    if not seen_removal_end:
                                        sub_phase, stage_folder = "拆除", "施工後-裸管"
                                        seen_removal_end = True
                                    else:
                                        sub_phase, stage_folder = "包覆", "施工前-裸管"
                                elif mat == "鋁箔(內)":
                                    sub_phase, stage_folder = "包覆", "施工中-鋁箔(內)"
                                    seen_removal_end = True
                                elif mat == "岩棉層":
                                    sub_phase, stage_folder = "包覆", "施工中-岩棉"
                                    seen_removal_end = True
                                elif mat == "積層鋁箔(外)":
                                    sub_phase, stage_folder = "包覆", "施工中-積層鋁箔(外)"
                                    seen_removal_end = True
                                elif mat == "新鐵皮":
                                    sub_phase, stage_folder = "包覆", "施工後-鐵皮"
                                    seen_removal_end = True
                            else:
                                if mat == "原貌":
                                    sub_phase, stage_folder = "拆除", "施工前-原貌"
                                elif mat == "岩棉層":
                                    if len(group) > 1 and not seen_removal_end:
                                        sub_phase, stage_folder = "拆除", "施工後-有岩棉層"
                                        seen_removal_end = True
                                    else:
                                        sub_phase, stage_folder = "包覆", "施工前-有岩棉層"
                                elif mat == "積層鋁箔(外)":
                                    sub_phase, stage_folder = "包覆", "施工中-積層鋁箔(外)"
                                    seen_removal_end = True
                                elif mat == "新鐵皮":
                                    sub_phase, stage_folder = "包覆", "施工後-鐵皮"
                                    seen_removal_end = True

                            full_rel = f"{base_rel}/{sys_folder}/{sub_phase}/{stage_folder}"
                            final_results.append({
                                "檔名": r["檔名"],
                                "處理狀態": "自動歸檔成功",
                                "案號": r["案號"],
                                "地點或牌面": r["地點或牌面"],
                                "系統別": sys_folder,
                                "作業階段": sub_phase,
                                "施工階段": stage_folder,
                                "材質標籤": mat,
                                "完整路徑": full_rel,
                                "拍攝時間": r["sort_dt"].strftime("%Y-%m-%d %H:%M"),
                                "bytes": r["bytes"]
                            })

                st.session_state.last_batch_results = final_results
                status_box.success(f"✅ 全部 {len(final_results)} 張照片分類完成！請檢視下方明細或直接下載完整 ZIP 歸檔包。")
    st.markdown("</div>", unsafe_allow_html=True)

    # 顯示本次處理結果與打包下載 ZIP（自動排除錯誤資料夾，僅生成正確最終路徑）
    if st.session_state.last_batch_results:
        st.markdown("<div class='mac-card'>", unsafe_allow_html=True)
        st.markdown("#### 📊 分類結果預覽與一鍵下載歸檔壓縮包")
        st.caption("💡 若發現某張照片分類有誤，請切換至「分頁 3」進行線上修正並同步更新雲端模型，再回來下載最新的乾淨壓縮包。")

        summary_rows = [{k: v for k, v in item.items() if k != "bytes"} for item in st.session_state.last_batch_results]
        summary_df = pd.DataFrame(summary_rows)
        st.dataframe(summary_df, use_container_width=True)

        # 即時在記憶體中打包 ZIP（只包含目前正確的資料夾結構，絕無殘留錯誤空資料夾）
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for item in st.session_state.last_batch_results:
                folder_p = item["完整路徑"]
                fname = item["檔名"]
                zf.writestr(f"01_原始高畫質歸檔/{folder_p}/{fname}", item["bytes"])
                if enable_resize:
                    thumb_bytes = resize_image_to_bytes(item["bytes"], target_w, target_h)
                    zf.writestr(f"02_Excel專用縮圖版_{target_w}x{target_h}/{folder_p}/{fname}", thumb_bytes)

            csv_bytes = summary_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            zf.writestr(f"處理結果總表_{datetime.now().strftime('%Y%m%d_%H%M')}.csv", csv_bytes)

        st.download_button(
            label="📦 下載完整分類歸檔包 (.ZIP，含原圖資料夾 + Excel 縮圖版 + CSV 總表)",
            data=zip_buf.getvalue(),
            file_name=f"管道工程照片歸檔包_{datetime.now().strftime('%Y%m%d_%H%M')}.zip",
            mime="application/zip",
            type="primary"
        )
        st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------
# 分頁 2：影像資料擴增工具箱 (Data Augmentation)
# ------------------------------------------------------------------
with tab2:
    st.markdown("<div class='mac-card'>", unsafe_allow_html=True)
    st.markdown("#### 🧬 線上影像資料擴增引擎（Data Augmentation）")
    st.caption("上傳原始樣本並指定所屬材質類別，系統將模擬工地強光、陰影與手持傾斜生成擴增資料集，並可直接一鍵注入雲端模型記憶庫。")

    c1, c2 = st.columns(2)
    with c1:
        aug_mat_class = st.selectbox("選擇這批樣本的標準材質類別：", MATERIAL_CLASSES)
        aug_mult = st.slider("每張原圖額外生成擴增張數：", min_value=1, max_value=10, value=3)
    with c2:
        opt_bright = st.checkbox("亮度隨機微調 (±25%) ── 模擬烈日曝曬與管架陰影", value=True)
        opt_contrast = st.checkbox("對比度與銳利化 (±20%) ── 強化岩棉纖維與鐵皮刻痕", value=True)
        opt_rotate = st.checkbox("輕微角度旋轉 (±8度) ── 模擬單手舉牌傾斜", value=True)
        opt_flip = st.checkbox("水平鏡像翻轉 ── 擴充不同管線走向視角", value=True)

    aug_files = st.file_uploader(
        f"上傳「{aug_mat_class}」的原始訓練照片（可多選）",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="aug_uploader"
    )

    if aug_files:
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("⚡ 執行資料擴增並產生訓練集 ZIP", type="primary"):
                aug_zip = io.BytesIO()
                total_gen = 0
                with zipfile.ZipFile(aug_zip, "w", zipfile.ZIP_DEFLATED) as zf:
                    for f in aug_files:
                        raw_b = f.getvalue()
                        zf.writestr(f"{aug_mat_class}/{f.name}", raw_b)
                        base_n, ext = os.path.splitext(f.name)
                        with Image.open(io.BytesIO(raw_b)) as img:
                            if img.mode in ("RGBA", "P"):
                                img = img.convert("RGB")
                            for m in range(1, aug_mult + 1):
                                a_img = img.copy()
                                if opt_flip and random.random() > 0.5:
                                    a_img = ImageOps.mirror(a_img)
                                if opt_rotate:
                                    a_img = a_img.rotate(random.uniform(-8.0, 8.0), resample=Image.Resampling.BICUBIC, fillcolor=(128, 128, 128))
                                if opt_bright:
                                    a_img = ImageEnhance.Brightness(a_img).enhance(random.uniform(0.75, 1.25))
                                if opt_contrast:
                                    a_img = ImageEnhance.Contrast(a_img).enhance(random.uniform(0.8, 1.2))
                                    a_img = ImageEnhance.Sharpness(a_img).enhance(random.uniform(0.9, 1.3))
                                out_b = io.BytesIO()
                                a_img.save(out_b, "JPEG", quality=90)
                                zf.writestr(f"{aug_mat_class}/{base_n}_aug{m}.jpg", out_b.getvalue())
                                total_gen += 1

                st.success(f"🎉 完成擴增！共產出 {len(aug_files) + total_gen} 張訓練樣本。")
                st.download_button(
                    label=f"📥 下載「{aug_mat_class}」擴增訓練集 (.ZIP)",
                    data=aug_zip.getvalue(),
                    file_name=f"擴增訓練集_{aug_mat_class}.zip",
                    mime="application/zip"
                )

        with col_btn2:
            if st.button("🧬 抽取代表性樣本直接注入雲端模型記憶庫"):
                pick = random.choice(aug_files)
                raw_b = pick.getvalue()
                # 生成一張光影模擬變體一併存入
                with Image.open(io.BytesIO(raw_b)) as img:
                    if img.mode in ("RGBA", "P"):
                        img = img.convert("RGB")
                    a_img = ImageEnhance.Brightness(img).enhance(0.82)
                    a_img = a_img.rotate(5.0, resample=Image.Resampling.BICUBIC, fillcolor=(128, 128, 128))
                    aug_b_io = io.BytesIO()
                    a_img.save(aug_b_io, "JPEG", quality=88)
                    aug_b = aug_b_io.getvalue()

                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                f1_name = f"aug_orig_{ts}_{pick.name}"
                f2_name = f"aug_var_{ts}_{pick.name}"
                p1, id1 = store.upload_sample_image(raw_b, f1_name)
                p2, id2 = store.upload_sample_image(aug_b, f2_name)

                cal_data["samples"].append({
                    "image_path": p1, "local_filename": f1_name, "drive_file_id": id1,
                    "board_text": f"材質基準_{aug_mat_class}", "material_state": aug_mat_class,
                    "note": f"擴增集代表原圖 ({aug_mat_class})"
                })
                cal_data["samples"].append({
                    "image_path": p2, "local_filename": f2_name, "drive_file_id": id2,
                    "board_text": f"材質基準_{aug_mat_class}", "material_state": aug_mat_class,
                    "note": f"擴增集光影/傾斜模擬樣本 ({aug_mat_class})"
                })
                cal_data["version"] = int(cal_data.get("version", 1)) + 1
                cal_data["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                store.save_calibration(cal_data)
                st.success(f"✅ 已將代表性樣本寫入雲端知識庫，模型升級至 v{cal_data['version']}！")
                st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------
# 分頁 3：分類錯誤照片線上修正與雲端模型持續訓練
# ------------------------------------------------------------------
with tab3:
    left_c, right_c = st.columns([1.15, 1])

    with left_c:
        st.markdown("<div class='mac-card'>", unsafe_allow_html=True)
        st.markdown("#### 🛠️ 1. 分類錯誤照片修正（自動帶入並可修改）")

        source_mode = st.radio(
            "選擇錯誤照片來源：",
            ["從「分頁 1」剛分類的批次中選取", "直接上傳單張誤判照片"],
            horizontal=True
        )

        selected_idx = None
        target_bytes = None
        target_fname = ""
        init_proj = ""
        init_loc = ""
        init_sys = "系統1_內外覆材更新"
        init_phase = "拆除"
        init_stage = "施工前-原貌"

        if source_mode == "從「分頁 1」剛分類的批次中選取":
            if not st.session_state.last_batch_results:
                st.info("目前尚未執行分頁 1 批次分類，請先至分頁 1 上傳分類，或切換為「直接上傳單張誤判照片」。")
            else:
                options = [f"[{i}] {x['檔名']} ➔ 目前：{x['完整路徑']}" for i, x in enumerate(st.session_state.last_batch_results)]
                chosen_opt = st.selectbox("選取分錯的照片：", options)
                selected_idx = int(chosen_opt.split("]")[0].replace("[", ""))
                item = st.session_state.last_batch_results[selected_idx]
                target_bytes = item["bytes"]
                target_fname = item["檔名"]
                init_proj = item.get("案號", "")
                init_loc = item.get("地點或牌面", "")
                if item.get("系統別") in SYSTEM_STRUCTURE:
                    init_sys = item["系統別"]
                if item.get("作業階段") in SYSTEM_STRUCTURE[init_sys]:
                    init_phase = item["作業階段"]
                if item.get("施工階段") in SYSTEM_STRUCTURE[init_sys][init_phase]:
                    init_stage = item["施工階段"]
        else:
            single_up = st.file_uploader("上傳誤判的施工照片", type=["jpg", "jpeg", "png"], key="cal_single_up")
            if single_up:
                target_bytes = single_up.getvalue()
                target_fname = single_up.name

        if target_bytes:
            st.image(target_bytes, caption=f"待校正照片：{target_fname}", width=280)

        edit_proj = st.text_input("案號 (若有，可編輯修改)：", value=init_proj, placeholder="無案號請留空")
        edit_loc = st.text_input("正確地點 / 牌面文字 (可編輯修改)：", value=init_loc, placeholder="例如 R4-90-3F-N3 或完整牌面文字")

        sys_keys = list(SYSTEM_STRUCTURE.keys())
        edit_sys = st.selectbox("正確系統別：", sys_keys, index=sys_keys.index(init_sys))
        phase_keys = list(SYSTEM_STRUCTURE[edit_sys].keys())
        edit_phase = st.selectbox("正確作業階段：", phase_keys, index=phase_keys.index(init_phase) if init_phase in phase_keys else 0)
        stage_keys = SYSTEM_STRUCTURE[edit_sys][edit_phase]
        edit_stage = st.selectbox("正確施工細分資料夾：", stage_keys, index=stage_keys.index(init_stage) if init_stage in stage_keys else 0)

        default_mat = STAGE_TO_MATERIAL.get(edit_stage, MATERIAL_CLASSES[0])
        edit_mat = st.selectbox("對應視覺材質標籤：", MATERIAL_CLASSES, index=MATERIAL_CLASSES.index(default_mat))
        edit_note = st.text_input("判讀特徵備註：", placeholder="例如：陰影下的岩棉層，容易誤判為原貌")

        if st.button("🚀 執行修正重歸檔（移除舊錯誤路徑）+ 寫入雲端模型記憶庫", type="primary"):
            if not target_bytes:
                st.warning("請先選取或上傳一張照片！")
            elif not edit_loc.strip():
                st.warning("請輸入正確的「地點」或「牌面文字」！")
            else:
                p_clean = sanitize_folder_name(edit_proj).replace("-", "").upper()
                l_clean = sanitize_folder_name(edit_loc).upper()
                if p_clean:
                    base_rel = f"{p_clean}/{l_clean}"
                    board_label = f"{p_clean}-{l_clean}"
                else:
                    base_rel = f"牌面_{l_clean}"
                    board_label = l_clean

                new_full_path = f"{base_rel}/{edit_sys}/{edit_phase}/{edit_stage}"

                # 1. 若來自批次結果，直接覆寫該筆歸檔路徑（ZIP 打包時自然不再產生舊錯誤資料夾）
                if selected_idx is not None:
                    st.session_state.last_batch_results[selected_idx].update({
                        "處理狀態": "人工修正重歸檔",
                        "案號": p_clean,
                        "地點或牌面": l_clean,
                        "系統別": edit_sys,
                        "作業階段": edit_phase,
                        "施工階段": edit_stage,
                        "材質標籤": edit_mat,
                        "完整路徑": new_full_path
                    })

                # 2. 上傳基準圖至 Google Drive 並更新版本號
                saved_name = f"cal_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{target_fname}"
                local_p, drive_id = store.upload_sample_image(target_bytes, saved_name)

                cal_data["samples"].append({
                    "image_path": local_p,
                    "local_filename": saved_name,
                    "drive_file_id": drive_id,
                    "board_text": board_label,
                    "material_state": edit_mat,
                    "note": edit_note.strip() or f"修正歸入 {edit_sys}/{edit_phase}/{edit_stage}"
                })
                cal_data["version"] = int(cal_data.get("version", 1)) + 1
                cal_data["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                store.save_calibration(cal_data)

                st.success(f"✅ 修正完成！已更新為新路徑 `{new_full_path}`（舊錯誤資料夾已自動移除），雲端模型升級至 v{cal_data['version']}！")
                st.rerun()

        st.divider()
        st.markdown("#### 📝 2. 現場字跡與材質判定微調規則（雲端同步注入 AI 核心）")
        new_rules = st.text_area("自訂經驗規則：", value=cal_data.get("custom_rules", ""), height=130)
        if st.button("🔄 儲存規則並更新雲端模型版本"):
            cal_data["custom_rules"] = new_rules.strip()
            cal_data["version"] = int(cal_data.get("version", 1)) + 1
            cal_data["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            store.save_calibration(cal_data)
            st.success(f"✅ 規則已同步至雲端，目前模型版本：v{cal_data['version']}")
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with right_c:
        st.markdown("<div class='mac-card'>", unsafe_allow_html=True)
        st.markdown("#### 📊 雲端模型版本與已學習知識庫")
        st.markdown(
            f"- **目前雲端模型版本：** `v{cal_data.get('version', 1)}`\n"
            f"- **最後校正更新時間：** `{cal_data.get('last_updated', '無')}`\n"
            f"- **累計基準參考樣本：** `{len(cal_data.get('samples', []))} 筆`"
        )

        samples = cal_data.get("samples", [])
        if samples:
            sample_df = pd.DataFrame([
                {
                    "編號": i + 1,
                    "正確材質": s.get("material_state", ""),
                    "基準標籤 / 牌面": s.get("board_text", ""),
                    "視覺特徵備註": s.get("note", "")
                }
                for i, s in enumerate(samples)
            ])
            st.dataframe(sample_df, use_container_width=True, height=360)

            del_idx = st.number_input("輸入欲刪除的樣本編號：", min_value=1, max_value=len(samples), value=1, step=1)
            if st.button("🗑️ 刪除指定編號樣本"):
                cal_data["samples"].pop(del_idx - 1)
                cal_data["version"] = int(cal_data.get("version", 1)) + 1
                cal_data["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                store.save_calibration(cal_data)
                st.rerun()
        else:
            st.info("目前尚未加入任何校正樣本。")
        st.markdown("</div>", unsafe_allow_html=True)