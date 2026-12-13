
import os
import re
import json
import hashlib
from io import BytesIO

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

load_dotenv()

# =====================================================
# 1. BASIC CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="配电网自动化技术智能体 | Trợ lý AI lưới điện",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_NAME = "glm-4.7-flash"
BASE_URL = "https://open.bigmodel.cn/api/paas/v4"

DATA_DIR = "knowledge_data"
INDEX_FILE = os.path.join(DATA_DIR, "knowledge_base.json")
PDF_DIR = os.path.join(DATA_DIR, "pdfs")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PDF_DIR, exist_ok=True)


# =====================================================
# 2. API CONFIGURATION
# =====================================================

def get_api_key():
    try:
        key = st.secrets.get("BIGMODEL_API_KEY", "")
        if key:
            return key
    except Exception:
        pass

    return os.getenv("BIGMODEL_API_KEY", "")


API_KEY = get_api_key()


def make_client():
    if not API_KEY:
        return None

    return OpenAI(
        api_key=API_KEY,
        base_url=BASE_URL,
        timeout=120,
    )


def call_glm(messages):
    client = make_client()

    if client is None:
        raise RuntimeError(
            "未配置 BigModel API Key。\n"
            "Chưa cấu hình BigModel API Key."
        )

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.4,
            max_tokens=5000,
        )

        answer = response.choices[0].message.content

        if not answer:
            raise RuntimeError("AI 未返回有效内容。")

        return answer

    except Exception as exc:
        msg = str(exc)
        upper = msg.upper()

        if "401" in upper or "AUTHENTICATION" in upper:
            raise RuntimeError(
                "API Key 无效，请检查 BigModel API Key。"
                " / API Key không hợp lệ."
            ) from exc

        if "429" in upper:
            raise RuntimeError(
                "请求频率达到限制，请稍后重试。"
                " / Đã đạt giới hạn yêu cầu."
            ) from exc

        if "INSUFFICIENT" in upper or "1113" in upper:
            raise RuntimeError(
                "API 账户额度不足，请检查 BigModel 账户。"
                " / Tài khoản API không đủ hạn mức."
            ) from exc

        raise RuntimeError(
            "BigModel API 请求失败：\n" + msg
        ) from exc


# =====================================================
# 3. INTERNET SEARCH
# =====================================================

def search_internet(question, max_results=5):
    if DDGS is None:
        return []

    results = []

    try:
        with DDGS() as search_engine:
            search_results = search_engine.text(
                question,
                max_results=max_results,
            )

            for item in search_results:
                title = item.get("title", "")
                body = item.get("body", "")
                url = item.get("href", "")

                if title and url:
                    results.append({
                        "title": title,
                        "body": body,
                        "url": url,
                    })

    except Exception:
        return []

    return results


def build_internet_context(results):
    if not results:
        return "未能获取可靠的外部网络搜索结果。"

    context = []

    for index, item in enumerate(results, 1):
        context.append(
            f"""
【外部资料 {index}】
标题：{item['title']}
摘要：{item['body']}
网址：{item['url']}
"""
        )

    return "\n\n".join(context)


# =====================================================
# 4. OCR ENGINE
# =====================================================

@st.cache_resource
def get_ocr_engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
        return RapidOCR()
    except Exception as exc:
        return None


def ocr_image(image):
    engine = get_ocr_engine()

    if engine is None:
        raise RuntimeError(
            "OCR 引擎未能加载。请检查 requirements.txt 中是否包含 "
            "rapidocr_onnxruntime，并检查 Streamlit Cloud 日志。"
            "\nOCR chưa tải được. Hãy kiểm tra requirements.txt "
            "và Logs trên Streamlit Cloud."
        )

    image_array = np.array(image.convert("RGB"))
    result, _ = engine(image_array)

    if not result:
        return ""

    lines = []

    for item in result:
        if len(item) >= 2 and item[1]:
            lines.append(str(item[1]))

    return "\n".join(lines)


# =====================================================
# 5. KNOWLEDGE BASE
# =====================================================

def load_knowledge_base():
    if not os.path.exists(INDEX_FILE):
        return []

    try:
        with open(INDEX_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

        return data if isinstance(data, list) else []

    except Exception:
        return []


def save_knowledge_base(chunks):
    os.makedirs(DATA_DIR, exist_ok=True)

    temp_file = INDEX_FILE + ".tmp"

    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)

    os.replace(temp_file, INDEX_FILE)


def split_text(text, chunk_size=1200, overlap=200):
    text = re.sub(r"\s+", " ", text or "").strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        part = text[start:end].strip()

        if len(part) >= 30:
            chunks.append(part)

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)

    return chunks


def calculate_file_hash(pdf_bytes):
    return hashlib.sha256(pdf_bytes).hexdigest()


def get_pdf_inventory(chunks):
    """
    Gom các đoạn kiến thức theo file.
    Mỗi file được định danh bằng SHA256.
    """

    books = {}

    for item in chunks:
        file_hash = item.get(
            "file_hash",
            item.get("book", "unknown"),
        )

        if file_hash not in books:
            books[file_hash] = {
                "name": item.get("book", "未命名文件"),
                "chunks": [],
                "pages": set(),
            }

        books[file_hash]["chunks"].append(item)
        books[file_hash]["pages"].add(item.get("page", 0))

    return books


def process_pdf(pdf_bytes, filename, file_hash, progress=None):
    """
    PDF 处理流程：
    1. 优先提取 PDF 自带文字。
    2. 如果页面文字过少，自动使用 OCR。
    3. OCR 不可用时明确报错。
    4. 单页失败不影响其他页面。
    """

    all_chunks = []
    document = None

    try:
        document = fitz.open(
            stream=pdf_bytes,
            filetype="pdf",
        )

        total_pages = len(document)

        if total_pages == 0:
            raise RuntimeError("PDF 没有页面。")

        # Kiểm tra OCR engine trước khi xử lý các trang scan
        ocr_engine = get_ocr_engine()

        ocr_needed = False
        ocr_success = False
        page_errors = []

        for page_number in range(total_pages):
            page_text = ""
            page = None

            try:
                page = document.load_page(page_number)

                # Bước 1: Trích xuất chữ có sẵn trong PDF
                page_text = (
                    page.get_text("text") or ""
                ).strip()

                # Bước 2: Nếu chữ quá ít, thử OCR
                if len(page_text) < 80:
                    ocr_needed = True

                    if ocr_engine is None:
                        raise RuntimeError(
                            "页面可能是扫描版 PDF，但 OCR 引擎未加载。"
                            " / Trang có thể là PDF scan nhưng OCR chưa tải được."
                        )

                    pix = page.get_pixmap(
                        matrix=fitz.Matrix(2, 2),
                        alpha=False,
                    )

                    image = Image.open(
                        BytesIO(pix.tobytes("png"))
                    ).convert("RGB")

                    image_array = np.array(image)

                    result, _ = ocr_engine(image_array)

                    ocr_lines = []

                    if result:
                        for item in result:
                            if len(item) >= 2 and item[1]:
                                ocr_lines.append(str(item[1]))

                    ocr_text = "\n".join(ocr_lines).strip()

                    if ocr_text:
                        ocr_success = True

                    # Chọn kết quả có nhiều chữ hơn
                    if len(ocr_text) > len(page_text):
                        page_text = ocr_text

                # Bước 3: Chia văn bản thành các đoạn
                page_chunks = split_text(page_text)

                for chunk in page_chunks:
                    all_chunks.append({
                        "book": filename,
                        "page": page_number + 1,
                        "text": chunk,
                        "file_hash": file_hash,
                    })

            except Exception as exc:
                page_errors.append(
                    f"第 {page_number + 1} 页：{str(exc)}"
                )

            if progress is not None:
                progress.progress(
                    (page_number + 1) / total_pages,
                    text=(
                        f"正在处理第 {page_number + 1}/{total_pages} 页"
                        f" / Đang xử lý trang {page_number + 1}/{total_pages}"
                    ),
                )

        # Không lấy được đoạn kiến thức nào
        if not all_chunks:
            if ocr_needed and ocr_engine is None:
                raise RuntimeError(
                    "PDF 没有可提取的文字，而且 OCR 引擎不可用。"
                    "\nPDF không có văn bản trích xuất được và OCR chưa hoạt động."
                )

            if page_errors:
                raise RuntimeError(
                    "未能提取有效文字。页面错误：\n"
                    + "\n".join(page_errors[:10])
                )

            raise RuntimeError(
                "未识别到有效文字。文件可能是空白 PDF、"
                "图片质量过低或文字无法识别。"
                "\nKhông nhận dạng được chữ. Có thể PDF trắng, "
                "ảnh quá mờ hoặc chữ không thể nhận dạng."
            )

        # Nếu có một số trang lỗi, vẫn trả về các trang thành công
        return all_chunks

    except Exception:
        raise

    finally:
        if document is not None:
            document.close()


# =====================================================
# 6. KNOWLEDGE SEARCH
# =====================================================

def search_knowledge(question, chunks, top_k=5):
    if not chunks:
        return []

    documents = [
        item.get("text", "")
        for item in chunks
    ]

    try:
        vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 4),
            max_features=50000,
            sublinear_tf=True,
        )

        matrix = vectorizer.fit_transform(documents)
        query_vector = vectorizer.transform([question])

        scores = cosine_similarity(
            query_vector,
            matrix,
        ).flatten()

        best_indices = scores.argsort()[::-1][:top_k]

        results = []

        for index in best_indices:
            if scores[index] <= 0:
                continue

            item = chunks[index].copy()
            item["score"] = float(scores[index])
            results.append(item)

        return results

    except Exception:
        return []


def build_knowledge_context(results):
    if not results:
        return (
            "知识库中没有检索到与问题直接相关的内容。"
            " / Không tìm thấy nội dung liên quan trong kho tài liệu."
        )

    context = []

    for index, item in enumerate(results, 1):
        context.append(
            f"""
【教材资料 {index}】
书名：{item['book']}
PDF页码：{item['page']}
内容：
{item['text']}
"""
        )

    return "\n\n".join(context)


# =====================================================
# 7. SOURCE COLLECTION
# =====================================================

def collect_sources(question, chunks):
    book_results = search_knowledge(
        question,
        chunks,
        top_k=5,
    )

    internet_results = search_internet(
        question,
        max_results=5,
    )

    book_context = build_knowledge_context(
        book_results
    )

    internet_context = build_internet_context(
        internet_results
    )

    return (
        book_results,
        internet_results,
        book_context,
        internet_context,
    )


# =====================================================
# 8. SESSION STATE
# =====================================================

if "knowledge_chunks" not in st.session_state:
    st.session_state.knowledge_chunks = load_knowledge_base()


# =====================================================
# 9. PROMPTS
# =====================================================

def prompt_for_question(
    question,
    knowledge_context,
    internet_context,
):
    return f"""
你是一名专业的配电网自动化技术专家和大学电气工程教师。

用户的问题：
{question}

==============================
第一部分：教师提供的教材资料
==============================

{knowledge_context}

==============================
第二部分：外部网络搜索资料
==============================

{internet_context}

==============================
回答规则：必须严格遵守
==============================

一、资料使用优先级

1. 首先检查教师提供的教材资料。
2. 如果教材已经包含相关知识，必须优先依据教材回答。
3. 不得为了使用外部资料而忽略教材中的相关内容。
4. 如果教材内容不完整，可以使用外部资料补充缺失部分。
5. 如果教材完全没有涉及该问题，可以主要依据可靠的外部资料回答。
6. 如果外部搜索也没有找到可靠资料，必须明确说明资料不足。

二、来源区分

1. 教材内容必须标明书名和 PDF 页码。
2. 外部资料必须标明网页标题和网址。
3. 不得把外部资料说成教材原文。
4. 不得编造书名、页码、网址、作者或数据。
5. 如果某个结论无法从资料中确认，必须说明。

三、回答质量

1. 先解释概念，再说明工作原理和实际用途。
2. 专业术语使用规范的电气工程术语。
3. 计算题必须写出公式、代入过程、单位和结果。
4. 不要只罗列资料，要综合分析后回答。
5. 对于教材与外部资料存在差异的地方，应指出差异。
6. 中文部分使用规范、自然的简体中文。
7. 越南语部分必须完整翻译中文答案，不得遗漏。
8. 不确定的信息要明确说明。

四、输出格式

严格按以下格式输出：

【中文回答】

一、基本概念
...

二、工作原理或详细分析
...

三、教材依据
说明使用了哪些教材内容及其 PDF 页码。
如果没有相关教材内容，明确说明。

四、外部补充资料
说明使用了哪些外部资料及网址。
如果没有使用外部资料，明确说明。

【越南语翻译】

完整翻译以上中文内容，保留原有结构、技术术语、计算步骤和来源。
"""


def prompt_for_image(
    image_text,
    knowledge_context,
    internet_context,
):
    return f"""
你是一名专业的电气工程和配电网自动化技术教师。

用户上传了一张题目图片。

OCR 识别到的文字：

{image_text}

==============================
第一部分：教师提供的教材资料
==============================

{knowledge_context}

==============================
第二部分：外部网络搜索资料
==============================

{internet_context}

==============================
回答规则
==============================

1. 首先根据 OCR 文字还原题目。
2. 如果 OCR 文字不完整或存在歧义，必须指出。
3. 优先使用教师提供的教材内容。
4. 教材内容不完整时，才使用外部资料补充。
5. 教材没有涉及相关知识时，可以使用外部资料回答。
6. 教材来源必须标注书名和 PDF 页码。
7. 外部来源必须标注网页标题和网址。
8. 不得编造教材内容、页码或外部网址。
9. 计算题必须列出公式、代入过程、单位和最终结果。
10. 如果 OCR 无法识别图形内容，必须明确说明。
11. 中文部分使用规范简体中文。
12. 越南语部分必须完整翻译中文答案。

严格按以下格式：

【中文回答】

一、题目识别
...

二、考查知识点
...

三、解题过程
...

四、教材依据
...

五、外部补充资料
...

【越南语翻译】

完整翻译以上中文内容。
"""


# =====================================================
# 10. DISPLAY ANSWERS
# =====================================================

def show_bilingual(answer):
    marker_cn = "【中文回答】"
    marker_vi = "【越南语翻译】"

    if marker_cn not in answer or marker_vi not in answer:
        st.warning(
            "AI 返回格式不完整，以下显示原始回答。"
        )
        st.markdown(answer)
        return

    before, after = answer.split(marker_vi, 1)
    chinese = before.split(marker_cn, 1)[1].strip()
    vietnamese = after.strip()

    tab_cn, tab_vi = st.tabs([
        "🇨🇳 中文回答 / Câu trả lời tiếng Trung",
        "🇻🇳 越南语翻译 / Bản dịch tiếng Việt",
    ])

    with tab_cn:
        st.markdown(
            '<div class="answer-panel"><h3>🇨🇳 中文回答</h3>'
            '<p>Phần trả lời bằng tiếng Trung</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown(chinese)

    with tab_vi:
        st.markdown(
            '<div class="answer-panel"><h3>🇻🇳 越南语翻译</h3>'
            '<p>Phần dịch tiếng Việt</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown(vietnamese)


def show_sources(book_results, internet_results):
    with st.expander(
        "📚 教材参考资料 / Tài liệu giáo trình"
    ):
        if not book_results:
            st.info(
                "没有检索到相关教材内容。"
                " / Không tìm thấy nội dung giáo trình liên quan."
            )
        else:
            for index, item in enumerate(book_results, 1):
                st.markdown(
                    f"**{index}. {item['book']} — "
                    f"PDF 第 {item['page']} 页**"
                )
                st.caption(
                    f"相关度：{item['score']:.3f}"
                )
                st.write(item["text"])
                st.divider()

    with st.expander(
        "🌐 外部网络参考资料 / Nguồn tham khảo Internet"
    ):
        if not internet_results:
            st.info(
                "没有获取到外部搜索结果。"
            )
        else:
            for index, item in enumerate(internet_results, 1):
                st.markdown(
                    f"**{index}. [{item['title']}]({item['url']})**"
                )
                st.write(item["body"])
                st.divider()


# =====================================================
# 11. STYLING
# =====================================================

st.markdown("""
<style>
:root {
    color-scheme: light;
}

.stApp {
    background: #F3F6FB;
    color: #172B4D;
}

.main .block-container {
    max-width: 1180px;
    padding-top: 1.6rem;
    padding-bottom: 3rem;
}

section[data-testid="stSidebar"] {
    background: #E8EFF8;
    border-right: 1px solid #C8D7E8;
}

section[data-testid="stSidebar"] * {
    color: #172B4D;
}

.hero {
    background: linear-gradient(115deg, #124A8C, #2476C8);
    color: white;
    border-radius: 16px;
    padding: 25px 28px;
    margin-bottom: 22px;
}

.hero h1 {
    color: white !important;
    font-size: 30px;
    margin: 0 0 8px 0;
}

.hero p {
    color: #EAF3FF !important;
    margin: 0;
    font-size: 15px;
    line-height: 1.8;
}

.section-note {
    color: #344B67;
    font-size: 15px;
    line-height: 1.8;
}

.answer-panel {
    background: #FFFFFF;
    border: 1px solid #C9D8EA;
    border-radius: 13px;
    padding: 15px 20px;
    margin-bottom: 12px;
    box-shadow: 0 2px 8px rgba(20,55,90,.05);
}

.answer-panel h3 {
    color: #1555A0 !important;
    margin: 0;
}

.answer-panel p {
    color: #526780;
    margin: 5px 0 0 0;
}

div[data-testid="stTextArea"] textarea {
    background: #FFFFFF !important;
    color: #172B4D !important;
    border: 1px solid #AFC2D9 !important;
    font-size: 16px !important;
}

div[data-testid="stFileUploader"] section {
    background: #FFFFFF;
    border: 1px dashed #91A9C5;
}

.stButton button {
    background: #1765B5;
    color: #FFFFFF !important;
    border: 0;
    border-radius: 9px;
    font-weight: 700;
    min-height: 42px;
}

.stButton button:hover {
    background: #104B8A;
    color: #FFFFFF !important;
}

.stTabs [data-baseweb="tab"] {
    color: #29445F !important;
    font-weight: 700;
}

.stTabs [aria-selected="true"] {
    color: #1555A0 !important;
}

.small-muted {
    color: #526780;
    font-size: 13px;
    line-height: 1.7;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 12. SIDEBAR
# =====================================================

with st.sidebar:
    st.markdown("## ⚡ 配电网 AI 助手")
    st.markdown("### Trợ lý AI lưới điện phân phối")

    st.divider()

    st.markdown("### 系统信息 / Thông tin hệ thống")

    st.write("**当前模型 / Mô hình hiện tại**")
    st.code(MODEL_NAME)

    st.caption("系统版本：4.2 / Phiên bản hệ thống: 4.2")

    st.divider()

    st.markdown("### 功能介绍 / Chức năng")

    st.markdown("""
    **💬 智能问答**

    Hỏi đáp thông minh

    **📷 图片题目求解**

    Giải bài bằng ảnh

    **📚 教材知识库**

    Kho kiến thức giáo trình

    **🌐 外部知识搜索**

    Tìm kiếm kiến thức bên ngoài

    **🇨🇳 中文讲解**

    Giải thích bằng tiếng Trung

    **🇻🇳 越南语翻译**

    Bản dịch tiếng Việt
    """)

    st.divider()

    if API_KEY:
        st.success("API Key 已配置 / API Key đã được cấu hình")
    else:
        st.warning("尚未配置 API Key / Chưa cấu hình API Key")

    if DDGS is not None:
        st.success("网络搜索模块已加载")
    else:
        st.warning("网络搜索模块未安装")

    st.markdown("**知识库状态 / Trạng thái kho tài liệu**")

    st.metric(
        "已建立知识片段 / Số đoạn kiến thức",
        len(st.session_state.knowledge_chunks),
    )

    inventory = get_pdf_inventory(
        st.session_state.knowledge_chunks
    )

    st.metric(
        "已入库文件 / Số file đã nhập",
        len(inventory),
    )


# =====================================================
# 13. HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <h1>⚡ 配电网自动化技术智能体</h1>
    <p>
        Trợ lý AI kỹ thuật tự động hóa lưới điện phân phối
    </p>
    <p>
        专业知识问答 · 图片题目识别 · 教材知识库检索 · 外部知识搜索
        <br/>
        Hỏi đáp chuyên ngành · Nhận dạng đề bài bằng ảnh · Tra cứu giáo trình · Tìm kiếm bên ngoài
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 14. MAIN TABS
# =====================================================

tab_qa, tab_image, tab_library = st.tabs([
    "💬 智能问答 / Hỏi đáp",
    "📷 图片题目求解 / Giải bài bằng ảnh",
    "📚 资料库管理 / Quản lý tài liệu",
])


# =====================================================
# 15. TEXT Q&A
# =====================================================

with tab_qa:
    st.subheader("💬 智能问答 / Hỏi đáp thông minh")

    st.markdown("""
    <p class="section-note">
    请输入配电网自动化、电力系统或电气工程相关问题。
    <br/>
    Nhập câu hỏi liên quan đến tự động hóa lưới điện phân phối,
    hệ thống điện hoặc kỹ thuật điện.
    <br/>
    系统将优先检索教师提供的教材，再使用外部资料补充。
    <br/>
    Hệ thống sẽ ưu tiên tra cứu giáo trình, sau đó dùng nguồn bên ngoài.
    </p>
    """, unsafe_allow_html=True)

    question = st.text_area(
        "问题内容 / Nội dung câu hỏi",
        placeholder=(
            "例如：什么是配电网馈线自动化？\n"
            "Ví dụ: Tự động hóa đường dây xuất tuyến là gì?"
        ),
        height=140,
        key="qa_input",
    )

    if st.button(
        "🚀 提交问题 / Gửi câu hỏi",
        key="qa_submit",
        use_container_width=True,
    ):
        if not question.strip():
            st.warning("请先输入问题。 / Vui lòng nhập câu hỏi trước.")

        else:
            with st.spinner(
                "正在优先检索教材，再搜索外部资料...\n"
                "Đang tra cứu giáo trình và nguồn bên ngoài..."
            ):
                try:
                    (
                        book_results,
                        internet_results,
                        book_context,
                        internet_context,
                    ) = collect_sources(
                        question,
                        st.session_state.knowledge_chunks,
                    )

                    answer = call_glm([
                        {
                            "role": "user",
                            "content": prompt_for_question(
                                question,
                                book_context,
                                internet_context,
                            ),
                        }
                    ])

                    st.success("回答完成 / Đã hoàn thành câu trả lời")

                    show_bilingual(answer)

                    show_sources(
                        book_results,
                        internet_results,
                    )

                except Exception as exc:
                    st.error("请求失败 / Yêu cầu thất bại")
                    st.code(str(exc))


# =====================================================
# 16. IMAGE QUESTION SOLVING
# =====================================================

with tab_image:
    st.subheader("📷 图片题目求解 / Giải bài bằng hình ảnh")

    st.markdown("""
    <p class="section-note">
    上传电气工程或配电网自动化相关题目图片。
    <br/>
    Tải lên ảnh đề bài liên quan đến kỹ thuật điện
    hoặc tự động hóa lưới điện.
    <br/>
    系统将通过 OCR 识别文字，优先检索教材，再使用外部资料补充。
    <br/>
    Hệ thống dùng OCR nhận dạng chữ, ưu tiên tra cứu giáo trình.
    </p>
    """, unsafe_allow_html=True)

    uploaded_image = st.file_uploader(
        "上传题目图片 / Tải ảnh đề bài lên",
        type=["png", "jpg", "jpeg", "webp"],
        key="question_image",
    )

    if uploaded_image is not None:
        try:
            image = Image.open(uploaded_image).convert("RGB")

            st.image(
                image,
                caption="已上传的题目图片 / Ảnh đề bài đã tải lên",
                use_container_width=True,
            )

            if st.button(
                "🔍 识别并解答 / Nhận dạng và giải bài",
                key="image_submit",
                use_container_width=True,
            ):
                with st.spinner(
                    "正在识别图片文字并检索资料...\n"
                    "Đang nhận dạng chữ và tra cứu tài liệu..."
                ):
                    image_text = ocr_image(image)

                    if not image_text.strip():
                        raise RuntimeError(
                            "未能从图片中识别出文字，请上传更清晰的图片。"
                            "\nKhông nhận dạng được chữ trong ảnh."
                        )

                    st.markdown(
                        "**OCR识别结果 / Nội dung nhận dạng OCR：**"
                    )

                    st.text_area(
                        "识别出的题目内容 / Nội dung đề bài",
                        value=image_text,
                        height=150,
                    )

                    (
                        book_results,
                        internet_results,
                        book_context,
                        internet_context,
                    ) = collect_sources(
                        image_text,
                        st.session_state.knowledge_chunks,
                    )

                    answer = call_glm([
                        {
                            "role": "user",
                            "content": prompt_for_image(
                                image_text,
                                book_context,
                                internet_context,
                            ),
                        }
                    ])

                    st.success(
                        "识别与解答完成 / Đã nhận dạng và giải xong"
                    )

                    show_bilingual(answer)

                    show_sources(
                        book_results,
                        internet_results,
                    )

        except Exception as exc:
            st.error(
                "图片识别或解答失败 / Nhận dạng hoặc giải ảnh thất bại"
            )
            st.code(str(exc))


# =====================================================
# 17. KNOWLEDGE LIBRARY
# =====================================================

with tab_library:
    st.subheader("📚 资料库管理 / Quản lý kho tài liệu")

    st.markdown("""
    上传教材 PDF，系统会自动提取文字。
    扫描版 PDF 会自动尝试使用 OCR 识别。

    Tải lên giáo trình PDF, hệ thống tự động trích xuất văn bản.
    Với PDF scan, hệ thống sẽ thử nhận dạng bằng OCR.
    """)

    st.info("""
    教材是 AI 回答专业问题时的优先依据。
    外部网络资料仅用于补充教材没有涉及或尚不完整的内容。

    Giáo trình là nguồn ưu tiên khi AI trả lời câu hỏi chuyên ngành.
    Tài liệu Internet chỉ dùng để bổ sung nội dung còn thiếu.
    """)

    uploaded_pdfs = st.file_uploader(
        "选择教材 PDF 文件（可多选） / "
        "Chọn file giáo trình PDF (có thể chọn nhiều file)",
        type=["pdf"],
        accept_multiple_files=True,
        key="library_upload",
    )

    if uploaded_pdfs:
        st.info(
            f"已选择 {len(uploaded_pdfs)} 个 PDF 文件。"
            f" / Đã chọn {len(uploaded_pdfs)} file PDF."
        )

        total_size = sum(
            pdf_file.size for pdf_file in uploaded_pdfs
        )

        st.caption(
            f"Tổng dung lượng: {total_size / (1024 * 1024):.2f} MB"
        )

        with st.expander("查看已选择的文件 / Xem file đã chọn"):
            for pdf_file in uploaded_pdfs:
                st.write(
                    f"📄 {pdf_file.name} — "
                    f"{pdf_file.size / (1024 * 1024):.2f} MB"
                )

    if st.button(
        "📥 导入教材并建立知识库 / "
        "Nhập giáo trình và tạo kho kiến thức",
        key="import_books",
        use_container_width=True,
    ):
        if not uploaded_pdfs:
            st.warning(
                "请先选择 PDF 文件。 / Vui lòng chọn file PDF trước."
            )

        else:
            success_count = 0
            skipped_count = 0
            failed_count = 0

            new_chunks = load_knowledge_base()

            st.markdown("### 导入进度 / Tiến trình nhập tài liệu")

            overall_progress = st.progress(0)

            for file_index, pdf_file in enumerate(uploaded_pdfs):
                filename = pdf_file.name
                pdf_bytes = pdf_file.getvalue()
                file_hash = calculate_file_hash(pdf_bytes)

                st.markdown(f"#### 📄 {filename}")

                already_added = any(
                    item.get("file_hash") == file_hash
                    for item in new_chunks
                )

                if already_added:
                    st.warning(
                        f"该文件已经导入，跳过：{filename}\n"
                        f"File này đã được nhập, bỏ qua."
                    )

                    skipped_count += 1

                    overall_progress.progress(
                        (file_index + 1) / len(uploaded_pdfs)
                    )
                    continue

                if not pdf_bytes.startswith(b"%PDF"):
                    st.error(
                        f"{filename} 不是有效的 PDF 文件。"
                        " / File không phải PDF hợp lệ."
                    )

                    failed_count += 1

                    overall_progress.progress(
                        (file_index + 1) / len(uploaded_pdfs)
                    )
                    continue

                file_progress = st.progress(0)

                try:
                    extracted_chunks = process_pdf(
                        pdf_bytes,
                        filename,
                        file_hash,
                        file_progress,
                    )

                    if not extracted_chunks:
                        raise RuntimeError(
                            "未提取到有效文字。"
                            " / Không trích xuất được văn bản."
                        )

                    # Lưu PDF gốc
                    stored_pdf_path = os.path.join(
                        PDF_DIR,
                        f"{file_hash}.pdf",
                    )

                    with open(stored_pdf_path, "wb") as pdf_out:
                        pdf_out.write(pdf_bytes)

                    # Thêm dữ liệu mới
                    updated_chunks = new_chunks + extracted_chunks

                    # Lưu trước, chỉ cập nhật trạng thái thành công
                    save_knowledge_base(updated_chunks)

                    new_chunks = updated_chunks
                    st.session_state.knowledge_chunks = new_chunks

                    st.success(
                        f"导入成功：{filename}\n"
                        f"已建立 {len(extracted_chunks)} 个知识片段。"
                        f"\nNhập thành công: {filename}. "
                        f"Tạo được {len(extracted_chunks)} đoạn kiến thức."
                    )

                    success_count += 1

                except Exception as exc:
                    failed_count += 1

                    st.error(
                        f"导入失败：{filename}\n"
                        f"Nhập file thất bại：{str(exc)}"
                    )

                overall_progress.progress(
                    (file_index + 1) / len(uploaded_pdfs)
                )

            st.session_state.knowledge_chunks = new_chunks

            st.divider()
            st.markdown("### 导入结果 / Kết quả nhập tài liệu")

            col1, col2, col3 = st.columns(3)

            col1.metric("成功 / Thành công", success_count)
            col2.metric("重复 / Trùng lặp", skipped_count)
            col3.metric("失败 / Thất bại", failed_count)

            st.success(
                "导入任务已完成。 / Đã hoàn thành quá trình nhập tài liệu."
            )

            st.rerun()

    # -------------------------------------------------
    # FILE INVENTORY
    # -------------------------------------------------

    st.divider()

    st.markdown(
        "### 已入库文件 / Danh sách tài liệu đã nhập vào kho"
    )

    chunks = st.session_state.knowledge_chunks
    books = get_pdf_inventory(chunks)

    if not books:
        st.warning(
            "当前知识库为空，请先上传教材 PDF。"
            "\nKho kiến thức hiện đang trống. Hãy nhập PDF trước."
        )

    else:
        st.success(
            f"当前共有 {len(books)} 个文件已成功入库。"
            f" / Hiện có {len(books)} file đã được nhập thành công."
        )

        for file_hash, book_data in books.items():
            book_name = book_data["name"]
            book_chunks = book_data["chunks"]
            pages = sorted(book_data["pages"])

            with st.container(border=True):
                col1, col2 = st.columns([5, 2])

                with col1:
                    st.markdown(f"**📘 {book_name}**")
                    st.caption(
                        f"SHA256: {file_hash[:16]}..."
                    )

                with col2:
                    st.success("已入库 / Đã nhập kho")

                col_a, col_b, col_c = st.columns(3)

                col_a.metric(
                    "知识片段 / Đoạn kiến thức",
                    len(book_chunks),
                )

                col_b.metric(
                    "页面数 / Số trang",
                    len(pages),
                )

                col_c.metric(
                    "状态 / Trạng thái",
                    "正常 / OK",
                )

                st.caption(
                    "已识别页面 / Các trang đã nhận dạng: "
                    + ", ".join(map(str, pages[:50]))
                    + (" ..." if len(pages) > 50 else "")
                )

                if st.button(
                    f"删除此教材 / Xóa tài liệu：{book_name}",
                    key="delete_" + str(file_hash),
                ):
                    remaining_chunks = [
                        item
                        for item in st.session_state.knowledge_chunks
                        if item.get(
                            "file_hash",
                            item.get("book"),
                        ) != file_hash
                    ]

                    stored_pdf_path = os.path.join(
                        PDF_DIR,
                        f"{file_hash}.pdf",
                    )

                    try:
                        if os.path.exists(stored_pdf_path):
                            os.remove(stored_pdf_path)
                    except Exception as exc:
                        st.warning(
                            f"PDF 文件删除失败：{str(exc)}"
                        )

                    save_knowledge_base(remaining_chunks)

                    st.session_state.knowledge_chunks = remaining_chunks

                    st.success(
                        "教材已从知识库删除。"
                        " / Đã xóa giáo trình khỏi kho kiến thức."
                    )

                    st.rerun()

    st.caption("""
    提示：删除教材会同时删除该教材建立的所有知识片段。

    Lưu ý: Xóa giáo trình sẽ xóa toàn bộ các đoạn kiến thức
    được tạo từ giáo trình đó.
    """)


# =====================================================
# 18. FOOTER
# =====================================================

st.divider()

st.markdown("""
<p style="text-align:center;color:#526780;font-size:13px;line-height:1.8;">
⚡ 配电网自动化技术智能体<br/>
Trợ lý AI kỹ thuật tự động hóa lưới điện phân phối<br/>
Powered by GLM-4.7-Flash
</p>
""", unsafe_allow_html=True)
