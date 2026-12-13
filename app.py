import os
import re
import json
import hashlib
from io import BytesIO
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
import fitz
import numpy as np
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from ddgs import DDGS
except ImportError:
    DDGS = None


# =====================================================
# 1. 基础配置
# =====================================================

load_dotenv()

st.set_page_config(
    page_title="配电网自动化技术智能体 | Trợ lý AI lưới điện",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_NAME = "glm-4.7-flash"
BASE_URL = "https://open.bigmodel.cn/api/paas/v4"

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "knowledge_data"
PDF_DIR = DATA_DIR / "pdfs"
INDEX_FILE = DATA_DIR / "knowledge_base.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. API 配置
# =====================================================

def get_api_key():
    try:
        key = st.secrets.get("BIGMODEL_API_KEY", "")
        if key:
            return key
    except Exception:
        pass
    return os.getenv("BIGMODEL_API_KEY", "")


def make_client():
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError(
            "未配置 BigModel API Key。\n"
            "Chưa cấu hình BigModel API Key. "
            "请在 Streamlit Secrets 中设置 BIGMODEL_API_KEY。"
        )
    return OpenAI(api_key=api_key, base_url=BASE_URL, timeout=120)


def call_glm(messages):
    try:
        client = make_client()
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.3,
            max_tokens=5000,
        )
        answer = response.choices[0].message.content
        if not answer:
            raise RuntimeError("AI 未返回有效内容。 / AI không trả về nội dung.")
        return answer
    except Exception as exc:
        message = str(exc)
        upper = message.upper()
        if "401" in upper or "AUTHENTICATION" in upper:
            raise RuntimeError("API Key 无效，请检查 BigModel API Key。 / API Key không hợp lệ.") from exc
        if "429" in upper:
            raise RuntimeError("请求频率达到限制，请稍后重试。 / Vượt giới hạn yêu cầu, hãy thử lại sau.") from exc
        if "INSUFFICIENT" in upper or "1113" in upper:
            raise RuntimeError("API 账户额度不足，请检查 BigModel 账户。 / Tài khoản BigModel không đủ hạn mức.") from exc
        raise RuntimeError(f"BigModel API 请求失败 / Yêu cầu API thất bại：{message}") from exc


# =====================================================
# 3. 知识库文件读写
# =====================================================

def load_knowledge_base():
    if not INDEX_FILE.exists():
        return []
    try:
        data = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_knowledge_base(chunks):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = INDEX_FILE.with_suffix(".tmp")
    temp_path.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp_path.replace(INDEX_FILE)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def split_text(text, chunk_size=1200, overlap=200):
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []

    output = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        piece = text[start:end].strip()
        if len(piece) >= 20:
            output.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return output


# =====================================================
# 4. OCR
# =====================================================

@st.cache_resource
def get_ocr_engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
        return RapidOCR()
    except Exception:
        return None


def run_ocr_on_image(image):
    engine = get_ocr_engine()
    if engine is None:
        return ""

    result, _ = engine(np.array(image.convert("RGB")))
    if not result:
        return ""

    lines = []
    for item in result:
        if len(item) >= 2 and item[1]:
            lines.append(str(item[1]))
    return "\n".join(lines)


def extract_pdf_text(pdf_bytes, progress_bar=None):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    all_pages = []
    total_pages = len(doc)
    ocr_engine = get_ocr_engine()

    for page_index in range(total_pages):
        page = doc.load_page(page_index)
        page_text = (page.get_text("text") or "").strip()

        if len(page_text) < 80 and ocr_engine is not None:
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            page_image = Image.open(BytesIO(pix.tobytes("png"))).convert("RGB")
            try:
                ocr_result, _ = ocr_engine(np.array(page_image))
                if ocr_result:
                    ocr_text = "\n".join(
                        str(item[1]) for item in ocr_result if len(item) >= 2 and item[1]
                    )
                    if len(ocr_text) > len(page_text):
                        page_text = ocr_text
            except Exception:
                pass

        for part_number, part in enumerate(split_text(page_text), start=1):
            all_pages.append({
                "page": page_index + 1,
                "part": part_number,
                "text": part,
            })

        if progress_bar is not None and total_pages:
            progress_bar.progress(
                (page_index + 1) / total_pages,
                text=f"正在处理第 {page_index + 1}/{total_pages} 页",
            )

    doc.close()
    return all_pages


def import_one_pdf(uploaded_file, current_chunks):
    raw = uploaded_file.getvalue()
    digest = sha256_bytes(raw)

    if any(item.get("file_hash") == digest for item in current_chunks):
        return current_chunks, "duplicate", 0

    filename = Path(uploaded_file.name).name
    extracted = extract_pdf_text(raw)

    if not extracted:
        return current_chunks, "empty", 0

    stored_name = f"{Path(filename).stem}_{digest[:12]}.pdf"
    (PDF_DIR / stored_name).write_bytes(raw)

    for item in extracted:
        item.update({
            "book": filename,
            "file_hash": digest,
            "stored_name": stored_name,
        })

    return current_chunks + extracted, "added", len(extracted)


def delete_document(file_hash, chunks):
    removed = [x for x in chunks if x.get("file_hash") == file_hash]
    remaining = [x for x in chunks if x.get("file_hash") != file_hash]

    stored_names = {x.get("stored_name") for x in removed if x.get("stored_name")}
    for stored_name in stored_names:
        try:
            (PDF_DIR / stored_name).unlink(missing_ok=True)
        except Exception:
            pass

    return remaining


# =====================================================
# 5. 检索教材
# =====================================================

def search_knowledge(question, chunks, top_k=5):
    if not chunks:
        return []

    texts = [item.get("text", "") for item in chunks]
    try:
        vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 4),
            max_features=50000,
            sublinear_tf=True,
        )
        matrix = vectorizer.fit_transform(texts)
        query_vector = vectorizer.transform([question])
        scores = cosine_similarity(query_vector, matrix).flatten()

        best_indices = scores.argsort()[::-1][:top_k]
        results = []
        for index in best_indices:
            if scores[index] > 0:
                result = chunks[index].copy()
                result["score"] = float(scores[index])
                results.append(result)
        return results
    except Exception:
        return []


def build_book_context(results):
    if not results:
        return "知识库中没有检索到相关教材内容。"

    sections = []
    for index, item in enumerate(results, start=1):
        sections.append(
            f"【教材片段 {index}】\n"
            f"书名：{item.get('book', '未命名')}\n"
            f"PDF页码：{item.get('page', '未知')}\n"
            f"内容：{item.get('text', '')}"
        )
    return "\n\n".join(sections)


# =====================================================
# 6. Internet search
# =====================================================

def search_internet(question, max_results=5):
    if DDGS is None:
        return []

    results = []
    try:
        with DDGS() as search_engine:
            for item in search_engine.text(question, max_results=max_results):
                title = item.get("title", "")
                url = item.get("href", "")
                body = item.get("body", "")
                if title and url:
                    results.append({"title": title, "url": url, "body": body})
    except Exception:
        return []
    return results


def build_internet_context(results):
    if not results:
        return "本次没有取得可用的外部网页资料。"
    return "\n\n".join(
        f"【外部资料 {i}】\n标题：{x['title']}\n摘要：{x['body']}\n网址：{x['url']}"
        for i, x in enumerate(results, start=1)
    )


def collect_sources(question, chunks, allow_internet=True):
    book_results = search_knowledge(question, chunks, top_k=5)

    best_score = max((x.get("score", 0) for x in book_results), default=0)
    need_web = allow_internet and (not book_results or best_score < 0.12)

    internet_results = search_internet(question) if need_web else []
    return (
        book_results,
        internet_results,
        build_book_context(book_results),
        build_internet_context(internet_results),
    )


# =====================================================
# 7. PROMPTS
# =====================================================

def prompt_for_question(question, book_context, internet_context):
    return f"""
你是一名专业的配电网自动化技术专家和大学电气工程教师。

用户问题：
{question}

================ 教材检索结果 ================
{book_context}

================ 外部网页资料 ================
{internet_context}

必须遵守以下规则：
1. 教材是首要依据。检索到相关教材内容时，先依据教材回答，保留教材术语、定义和逻辑。
2. 只有教材没有涉及、明显不完整，或题目需要最新信息时，才使用外部网页补充。
3. 如果没有教材内容，明确说明“本次未检索到相关教材内容”，不得假装答案来自教材。
4. 教材引用必须写出准确书名和 PDF 页码；网页引用必须写出标题和网址。不得编造来源。
5. 如果外部搜索没有结果，只能标注为一般知识，不能伪造网页引用。
6. 先解释概念和实际用途，再说明原理；计算题必须列公式、代入、单位和结果。
7. 不要把推测写成确定事实；资料不足时明确说明。
8. 必须完整提供中文回答和越南语翻译，越南语不得省略内容。

严格使用以下结构：

【中文回答】
一、基本概念
二、工作原理或详细分析
三、教材依据
四、外部补充资料（没有使用时写明“本次未使用外部资料”）

【越南语翻译】
完整翻译以上中文内容，保留结构、术语、公式、计算过程和来源。
"""


def prompt_for_image(ocr_text, book_context, internet_context):
    return f"""
你是一名专业的电气工程和配电网自动化技术教师。

图片 OCR 识别文字：
{ocr_text}

================ 教材检索结果 ================
{book_context}

================ 外部网页资料 ================
{internet_context}

必须遵守：
1. 先根据 OCR 文字还原题目；有歧义或缺失时明确指出，不得擅自补造条件。
2. 优先依据教材，保留教材术语和解题逻辑；教材没有涉及或不完整时才使用外部资料。
3. 教材引用必须标明书名和 PDF 页码；网页引用必须标明标题和网址，不得编造。
4. OCR 无法识别电路图、曲线、表格或图形关系时，必须说明仅凭 OCR 文字无法确认。
5. 计算题写出公式、符号含义、代入过程、单位和结果。
6. 必须完整提供中文回答和越南语翻译。

严格使用以下结构：

【中文回答】
一、题目识别
二、考查知识点
三、解题过程
四、教材依据
五、外部补充资料（没有使用时写明“本次未使用外部资料”）

【越南语翻译】
完整翻译以上中文内容。
"""


# =====================================================
# 8. ANSWER & SOURCE DISPLAY
# =====================================================

def show_bilingual(answer):
    marker_cn = "【中文回答】"
    marker_vi = "【越南语翻译】"

    if marker_cn not in answer or marker_vi not in answer:
        st.warning("AI 返回格式不完整，以下显示原始回答。")
        st.markdown(answer)
        return

    before, after = answer.split(marker_vi, 1)
    chinese = before.split(marker_cn, 1)[1].strip()
    vietnamese = after.strip()

    tab_cn, tab_vi = st.tabs(["🇨🇳 中文回答", "🇻🇳 越南语翻译"])
    with tab_cn:
        st.markdown(chinese)
    with tab_vi:
        st.markdown(vietnamese)


def show_sources(book_results, internet_results):
    with st.expander("📚 教材参考资料 / Nguồn giáo trình"):
        if not book_results:
            st.info("没有检索到相关教材内容。 / Không tìm thấy nội dung giáo trình liên quan.")
        else:
            seen = set()
            for item in book_results:
                key = (item.get("book"), item.get("page"))
                if key in seen:
                    continue
                seen.add(key)
                st.markdown(f"**{item.get('book')} — PDF 第 {item.get('page')} 页**")
                st.caption(f"相关度：{item.get('score', 0):.3f}")
                st.write(item.get("text", ""))

    with st.expander("🌐 外部网络参考资料 / Nguồn Internet"):
        if not internet_results:
            st.info("本次没有使用外部网页资料。 / Lần này không sử dụng nguồn Internet.")
        else:
            for item in internet_results:
                st.markdown(f"- [{item['title']}]({item['url']})")
                if item.get("body"):
                    st.caption(item["body"])
