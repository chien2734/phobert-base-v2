import streamlit as st
from transformers import pipeline
import sqlite3
from datetime import datetime
import re
import pandas as pd
from typing import Dict, Any

# Thêm try-catch để tránh lỗi nếu chưa cài underthesea
try:
    from underthesea import text_normalize, word_tokenize
except ImportError:
    st.error("Thiếu thư viện 'underthesea'. Vui lòng chạy: pip install underthesea")
    st.stop()

# ---------- CONFIG ----------
DB_PATH = "sentiments.db"
MODEL_PATH = r"C:\Users\Admin\SGU-Document\Seminar_chuyen_de\phobert-base-v2\model"  
MIN_INPUT_LENGTH = 5

# ---------- CUSTOM CSS ----------
def inject_custom_css():
    st.markdown("""
    <style>
        .main { background-color: #f8f9fa; }
        h1 { color: #2c3e50; font-family: 'Helvetica Neue', sans-serif; }
        .stTextArea textarea { border-radius: 10px; border: 1px solid #ced4da; box-shadow: inset 0 1px 2px rgba(0,0,0,0.075); }
        .metric-card { background-color: white; padding: 20px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); text-align: center; }
        .positive-card { border-left: 5px solid #28a745; }
        .negative-card { border-left: 5px solid #dc3545; }
        .neutral-card { border-left: 5px solid #ffc107; }
        .stButton>button { border-radius: 20px; font-weight: bold; width: 100%; }
        /* Style cho info box ở sidebar */
        .model-info {
            padding: 10px;
            background-color: #e9ecef;
            border-radius: 5px;
            margin-bottom: 20px;
            font-size: 0.9em;
            color: #495057;
        }
    </style>
    """, unsafe_allow_html=True)

# ---------- UTILITIES ----------
def normalize_text(s: str) -> str:
    if not s: return ""
    s_norm = text_normalize(s)
    tokens = word_tokenize(s_norm, format="text")
    return tokens

# ---------- DATABASE ----------
def init_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS sentiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            sentiment TEXT NOT NULL,
            score REAL,
            timestamp TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS test_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            model_name TEXT,
            total_samples INTEGER,
            correct_count INTEGER,
            accuracy REAL
        )
    """)
    conn.commit()
    return conn

def save_record(conn, text: str, sentiment: str, score: float):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c = conn.cursor()
    c.execute("INSERT INTO sentiments (text, sentiment, score, timestamp) VALUES (?, ?, ?, ?)",
              (text, sentiment, float(score), ts))
    conn.commit()

def fetch_history(conn, limit: int = 100):
    c = conn.cursor()
    c.execute("SELECT id, text, sentiment, score, timestamp FROM sentiments ORDER BY id DESC LIMIT ?", (limit,))
    return c.fetchall()

def save_test_run(conn, model_name, total, correct, accuracy):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c = conn.cursor()
    c.execute("INSERT INTO test_history (timestamp, model_name, total_samples, correct_count, accuracy) VALUES (?, ?, ?, ?, ?)",
              (ts, model_name, total, correct, float(accuracy)))
    conn.commit()

def fetch_test_history(conn, limit: int = 20):
    c = conn.cursor()
    c.execute("SELECT timestamp, model_name, total_samples, correct_count, accuracy FROM test_history ORDER BY id DESC LIMIT ?", (limit,))
    return c.fetchall()

# ---------- MODEL LOADING ----------
@st.cache_resource(show_spinner=False)
def load_pipeline(model_path):
    try:
        clf = pipeline("sentiment-analysis", model=model_path, tokenizer=model_path)
        return clf, None
    except Exception as e:
        return None, f"Lỗi tải model: {e}"

# ---------- SENTIMENT LOGIC ----------
def determine_sentiment(result: Dict[str, Any], classifier) -> Dict[str, Any]:
    label_raw = result.get("label", "")
    score = float(result.get("score", 0.0))
    
    id2label = {}
    try:
        if hasattr(classifier.model.config, "id2label"):
            id2label = classifier.model.config.id2label
    except: pass

    label_text = label_raw
    if label_raw.startswith("LABEL_"):
        try:
            idx = int(label_raw.split("_")[1])
            label_text = id2label.get(str(idx), label_raw) 
        except: pass
    
    lbl = label_text.upper()

    if "POS" in lbl: 
        return {"label": label_text, "score": score, "normalized": "POSITIVE"}
    if "NEG" in lbl: 
        return {"label": label_text, "score": score, "normalized": "NEGATIVE"}
    if "NEU" in lbl: 
        return {"label": label_text, "score": score, "normalized": "NEUTRAL"}
        
    if "POSITIVE" in lbl: 
        return {"label": label_text, "score": score, "normalized": "POSITIVE"}
    if "NEGATIVE" in lbl: 
        return {"label": label_text, "score": score, "normalized": "NEGATIVE"}
    
    return {"label": label_text, "score": score, "normalized": "NEUTRAL"}

# ---------- SAMPLE TESTS ----------
SAMPLE_TESTS = [
    ("Hôm nay tôi rất vui", "POSITIVE"),
    ("Món ăn này quá dở, tôi không thích", "NEGATIVE"),
    ("Thời tiết bình thường", "NEUTRAL"),
    ("Rat vui hom nay", "POSITIVE"),
    ("Công việc ổn định", "NEUTRAL"),
    ("Phim này hay lắm", "POSITIVE"),
    ("Tôi buồn vì thất bại", "NEGATIVE"),
    ("Ngày mai đi học", "NEUTRAL"),
    ("Cảm ơn bạn rất nhiều", "POSITIVE"),
    ("Mệt mỏi quá hôm nay", "NEGATIVE"),
]

# ---------- MAIN UI ----------
def main():
    st.set_page_config(page_title="VN Sentiment AI", page_icon="🤖", layout="wide")
    inject_custom_css()

    with st.sidebar:
        st.header("⚙️ Hệ thống")
        st.markdown("---")
        
        st.markdown("**Model đang kích hoạt:**")
        st.markdown(f"""
        <div class="model-info">
            🧠 <b>PhoBERT (Local)</b><br>
            <span style="font-size:0.8em; color:#6c757d">Path: {MODEL_PATH}</span>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("🔄 Khởi động lại AI", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()
            
        st.markdown("---")
        st.subheader("🗑️ Dữ liệu")
        if st.button("Xoá lịch sử phân tích", type="primary", use_container_width=True):
            conn = init_db()
            c = conn.cursor()
            c.execute("DELETE FROM sentiments")
            c.execute("DELETE FROM test_history")
            conn.commit()
            st.toast("Đã xóa dữ liệu sạch sẽ!", icon="✅")
            st.rerun()

        st.markdown("---")
        st.caption("Đồ án môn học: Seminar Chuyên đề")

    # --- HEADER ---
    col_h1, col_h2 = st.columns([1, 4])
    with col_h1:
        st.image("https://cdn-icons-png.flaticon.com/512/4712/4712035.png", width=80) 
    with col_h2:
        st.title("Trợ Lý Phân Loại Cảm Xúc Tiếng Việt")
        st.markdown("**Sử dụng mô hình PhoBERT (Pre-trained Transformer)**")

    # --- LOAD MODEL (TỰ ĐỘNG) ---
    with st.spinner("🚀 Đang tải mô hình PhoBERT..."):
        classifier, error_msg = load_pipeline(MODEL_PATH)
        
    if error_msg:
        st.error(f"❌ Không thể tải model: {error_msg}")
        st.warning("Vui lòng kiểm tra lại đường dẫn thư mục MODEL_PATH trong code.")
        return
    else:
        st.success("✅ Hệ thống đã sẵn sàng!", icon="🟢")

    st.markdown("---")

    # --- INPUT SECTION ---
    col_input, col_result = st.columns([3, 2], gap="large")
    with col_input:
        st.subheader("📝 Nhập liệu")
        user_input = st.text_area("Nội dung bình luận/đánh giá:", height=150, placeholder="Ví dụ: Chất lượng sản phẩm rất tuyệt vời, giao hàng nhanh...")
        
        if st.button("🔍 Phân loại cảm xúc", type="primary"):
            text_raw = user_input or ""
            text = normalize_text(text_raw)
            if len(text) < MIN_INPUT_LENGTH:
                st.warning(f"Vui lòng nhập câu dài hơn {MIN_INPUT_LENGTH} ký tự.", icon="⚠️")
            else:
                with st.spinner("AI đang đọc hiểu..."):
                    try:
                        out = classifier(text)
                        out0 = out[0] if isinstance(out, list) else out
                        det = determine_sentiment(out0, classifier)
                        
                        conn = init_db()
                        save_record(conn, text, det["normalized"], det["score"])
                        st.session_state['last_result'] = {"sentiment": det["normalized"], "score": det["score"], "text": text}
                    except Exception as e:
                        st.error(f"Lỗi phân tích: {e}")

    # --- RESULT SECTION ---
    with col_result:
        st.subheader("📊 Kết quả phân tích")
        if 'last_result' in st.session_state:
            res = st.session_state['last_result']
            sent = res['sentiment']
            scr = res['score']
            txt = res['text']
            if sent == "POSITIVE":
                color, icon, vn_label, card_class = "#28a745", "😊", "TÍCH CỰC", "positive-card"
            elif sent == "NEGATIVE":
                color, icon, vn_label, card_class = "#dc3545", "☹️", "TIÊU CỰC", "negative-card"
            else:
                color, icon, vn_label, card_class = "#ffc107", "😐", "TRUNG TÍNH", "neutral-card"

            st.markdown(f"""
            <div class="metric-card {card_class}">
                <h3 style="color: {color}; margin:0;">{icon} {vn_label}</h3>
                <p style="font-size: 1.2em; font-weight: bold; margin-top: 10px;">Độ tin cậy: {scr*100:.1f}%</p>
                <p style="font-size: 0.8em; color: grey;">Nội dung: {txt}...</p>
            </div>
            """, unsafe_allow_html=True)
            st.progress(scr, text=f"Confidence Score: {scr:.4f}")
        else:
            st.info("Kết quả sẽ hiển thị tại đây sau khi bạn nhấn nút Phân tích.")

    # --- HISTORY SECTION ---
    st.markdown("---")
    with st.expander("📜 Lịch sử phân tích (50 lần gần nhất)", expanded=False):
        conn = init_db()
        history = fetch_history(conn, limit=50)
        if history:
            df = pd.DataFrame(history, columns=["ID", "Nội dung", "Cảm xúc", "Điểm số", "Thời gian"])
            st.dataframe(
                df.style.map(lambda x: 'color: green' if x == 'POSITIVE' else ('color: red' if x == 'NEGATIVE' else 'color: orange'), subset=['Cảm xúc']),
                use_container_width=True, hide_index=True
            )
        else:
            st.caption("Chưa có dữ liệu lịch sử.")

    # --- TEST SUITE SECTION ---
    with st.expander("🛠️ Kiểm tra độ chính xác (Test Suite)", expanded=False):
        st.write("Chạy bộ test mẫu để đánh giá model PhoBERT.")
        if st.button("🚀 Chạy Test Suite"):
            correct = 0
            results = []
            progress_bar = st.progress(0)
            
            for i, (txt, expected) in enumerate(SAMPLE_TESTS):
                tnorm = normalize_text(txt)
                try:
                    o = classifier(tnorm)
                    out0 = o[0] if isinstance(o, list) else o
                    det = determine_sentiment(out0, classifier)
                    pred = det["normalized"]
                    score = det["score"]
                except:
                    pred = "ERROR"
                    score = 0.0
                
                ok = (pred == expected)
                if ok: correct += 1
                
                results.append({"Câu mẫu": txt, "Mong đợi": expected, "Dự đoán": pred, "Trùng khớp": "✅" if ok else "❌", "Score": f"{score:.2f}"})
                progress_bar.progress((i + 1) / len(SAMPLE_TESTS))
            
            accuracy = correct / len(SAMPLE_TESTS) * 100.0
            
            conn = init_db()
            save_test_run(conn, "PhoBERT Local", len(SAMPLE_TESTS), correct, accuracy)
            
            col_res1, col_res2 = st.columns(2)
            with col_res1:
                st.metric("Độ chính xác (Accuracy)", f"{accuracy:.1f}%")
            with col_res2:
                if accuracy >= 65.0: st.success("Đạt yêu cầu (>= 65%)")
                else: st.warning("Cần cải thiện (< 65%)")
            
            st.table(pd.DataFrame(results))
        
        st.markdown("---")
        st.subheader("📅 Nhật ký các lần chạy Test")
        conn = init_db()
        test_history = fetch_test_history(conn)
        if test_history:
            df_test = pd.DataFrame(test_history, columns=["Thời gian", "Model", "Tổng câu", "Số câu đúng", "Độ chính xác (%)"])
            st.dataframe(df_test.style.format({"Độ chính xác (%)": "{:.1f}"}), use_container_width=True, hide_index=True)

if __name__ == "__main__":
    main()


