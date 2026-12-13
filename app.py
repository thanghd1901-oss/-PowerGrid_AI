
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

# Internet search
try:
    from ddgs import DDGS
except ImportError:
    DDGS = None

load_dotenv()

# =====================================================
# 1. BASIC CONFIGURATION / 基础配置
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

os.makedirs(DATA_DIR, exist_ok=True)


# =====================================================
# 2. API CONFIGURATION / API 配置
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
            "Chưa cấu hình BigModel API Key.\n"
            "请在 Streamlit Secrets 中设置 BIGMODEL_API_KEY。\n"
            "Vui lòng thiết lập BIGMODEL_API_KEY trong Streamlit Secrets."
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
            raise RuntimeError(
                "AI 未返回有效内容。 / AI không trả về nội dung hợp lệ."
            )

        return answer

    except Exception as exc:
        msg = str(exc)
        upper = msg.upper()

        if "401" in upper or "AUTHENTICATION" in upper:
            raise RuntimeError(
                "API Key 无效，请检查 BigModel API Key。\n"
                "API Key không hợp lệ, vui lòng kiểm tra lại."
            ) from exc

        if "429" in upper:
            raise RuntimeError(
                "请求频率达到限制，请稍后重试。\n"
                "Đã đạt giới hạn tần suất yêu cầu, vui lòng thử lại sau."
            ) from exc

        if "INSUFFICIENT" in upper or "1113" in upper:
            raise RuntimeError(
                "API 账户额度不足，请检查 BigModel 账户。\n"
                "Tài khoản API không đủ hạn mức, vui lòng kiểm tra tài khoản BigModel."
            ) from exc

        raise RuntimeError(
            "BigModel API 请求失败 / Yêu cầu BigModel API thất bại：\n" + msg
        ) from exc


# =====================================================
# 3. INTERNET SEARCH / 网络搜索
# =====================================================

def search_internet(question, max_results=5):
    """
    Tìm kiếm thông tin bên ngoài.
    Trả về tiêu đề, nội dung tóm tắt và đường dẫn nguồn.
    """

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

                if not title or not url:
                    continue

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
        return (
            "未能获取可靠的外部网络搜索结果。"
            " / Không lấy được kết quả tìm kiếm Internet đáng tin cậy."
        )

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
# 4. OCR ENGINE / OCR 识别引擎
# =====================================================

@st.cache_resource
def get_ocr_engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
        return RapidOCR()
    except Exception:
        return None


def ocr_image(image):
    engine = get_ocr_engine()

    if engine is None:
        raise RuntimeError(
            "OCR 引擎尚未安装，请检查 requirements.txt。\n"
            "Chưa cài đặt công cụ OCR, vui lòng kiểm tra requirements.txt."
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
# 5. KNOWLEDGE BASE / 教材知识库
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
    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)


def split_text(text, chunk_size=1200, overlap=200):
    text = re.sub(r"\s+", " ", text).strip()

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

        start = end - overlap

    return chunks


def process_pdf(pdf_bytes, filename, progress=None):
    document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf",
    )

    all_chunks = []
    total_pages = len(document)

    ocr_engine = get_ocr_engine()

    for page_number in range(total_pages):
        page = document.load_page(page_number)

        # 优先提取 PDF 原有文字
        text = page.get_text("text").strip()

        # 扫描版 PDF 尝试 OCR
        if len(text) < 80 and ocr_engine is not None:
            pix = page.get_pixmap(
                matrix=fitz.Matrix(2, 2),
                alpha=False,
            )

            image = Image.open(
                BytesIO(pix.tobytes("png"))
            ).convert("RGB")

            try:
                text = ocr_image(image)
            except Exception:
                text = ""

        page_chunks = split_text(text)

        for chunk in page_chunks:
            all_chunks.append({
                "book": filename,
                "page": page_number + 1,
                "text": chunk,
            })

        if progress is not None and total_pages > 0:
            progress.progress(
                (page_number + 1) / total_pages,
                text=(
                    f"正在处理第 {page_number + 1}/{total_pages} 页"
                    f" / Đang xử lý trang {page_number + 1}/{total_pages}"
                ),
            )

    document.close()

    return all_chunks


def search_knowledge(question, chunks, top_k=5):
    """
    Tìm các đoạn giáo trình liên quan đến câu hỏi.
    """

    if not chunks:
        return []

    documents = [item["text"] for item in chunks]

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
            " / Không tìm thấy nội dung liên quan trực tiếp trong kho tài liệu."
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
# 6. SOURCE COLLECTION / 资料收集
# =====================================================

def collect_sources(question, chunks):
    """
    Quy trình:
    1. Tìm trong sách trước.
    2. Tìm Internet để bổ sung.
    3. Gửi cả hai nhóm nguồn cho AI phân tích.
    """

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


# Khởi tạo kho tài liệu
if "knowledge_chunks" not in st.session_state:
    st.session_state.knowledge_chunks = load_knowledge_base()


# =====================================================
# 7. PROMPTS / AI 提示词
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
5. 对于教材与外部资料存在差异的地方，应指出差异，不要擅自混为一谈。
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
2. 如果 OCR 文字不完整或存在歧义，必须指出，不得擅自补造题目条件。
3. 优先使用教师提供的教材内容。
4. 教材内容不完整时，才使用外部资料补充。
5. 教材没有涉及相关知识时，可以使用外部资料回答，但必须明确说明。
6. 教材来源必须标注书名和 PDF 页码。
7. 外部来源必须标注网页标题和网址。
8. 不得编造教材内容、页码或外部网址。
9. 计算题必须列出公式、代入过程、单位和最终结果。
10. 如果题目涉及电路图，而 OCR 无法识别图形内容，必须明确说明。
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
# 8. DISPLAY ANSWERS / 显示双语答案
# =====================================================

def show_bilingual(answer):
    marker_cn = "【中文回答】"
    marker_vi = "【越南语翻译】"

    if marker_cn not in answer or marker_vi not in answer:
        st.warning(
            "AI 返回格式不完整，以下显示原始回答。"
            " / Định dạng câu trả lời chưa đầy đủ."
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
                " / Không lấy được kết quả tìm kiếm bên ngoài."
            )
        else:
            for index, item in enumerate(internet_results, 1):
                st.markdown(
                    f"**{index}. [{item['title']}]({item['url']})**"
                )
                st.write(item["body"])
                st.divider()


# =====================================================
# 9. STYLING / 页面样式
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
# 10. SIDEBAR / 侧边栏
# =====================================================

with st.sidebar:
    st.markdown("## ⚡ 配电网 AI 助手")
    st.markdown("### Trợ lý AI lưới điện phân phối")

    st.divider()

    st.markdown("### 系统信息 / Thông tin hệ thống")

    st.write("**当前模型 / Mô hình hiện tại**")
    st.code(MODEL_NAME)

    st.caption(
        "系统版本：4.0 / Phiên bản hệ thống: 4.0"
    )

    st.divider()

    st.markdown("### 功能介绍 / Chức năng")

    st.markdown("""
    **💬 智能问答**

    Hỏi đáp thông minh

    **📷 图片题目求解**

    Giải bài bằng hình ảnh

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
        st.success(
            "API Key 已配置 / API Key đã được cấu hình"
        )
    else:
        st.warning(
            "尚未配置 API Key / Chưa cấu hình API Key"
        )

    if DDGS is not None:
        st.success(
            "网络搜索模块已加载 / Đã tải mô-đun tìm kiếm Internet"
        )
    else:
        st.warning(
            "网络搜索模块未安装 / Chưa cài mô-đun tìm kiếm Internet"
        )

    st.markdown("**知识库状态 / Trạng thái kho tài liệu**")

    st.metric(
        "已建立知识片段 / Số đoạn kiến thức",
        len(st.session_state.knowledge_chunks),
    )

    st.markdown("""
    <p class="small-muted">
    配电网自动化技术智能体<br/>
    Trợ lý AI kỹ thuật tự động hóa lưới điện phân phối
    </p>
    """, unsafe_allow_html=True)


# =====================================================
# 11. HEADER / 页面标题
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
# 12. MAIN TABS / 主功能区
# =====================================================

tab_qa, tab_image, tab_library = st.tabs([
    "💬 智能问答 / Hỏi đáp",
    "📷 图片题目求解 / Giải bài bằng ảnh",
    "📚 资料库管理 / Quản lý tài liệu",
])


# =====================================================
# 13. TEXT Q&A / 智能问答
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
    Hệ thống sẽ ưu tiên tra cứu giáo trình của thầy,
    sau đó mới dùng nguồn bên ngoài để bổ sung.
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
            st.warning(
                "请先输入问题。 / Vui lòng nhập câu hỏi trước."
            )

        else:
            with st.spinner(
                "正在优先检索教材，再搜索外部资料...\n"
                "Đang ưu tiên tra cứu giáo trình, sau đó tìm nguồn bên ngoài..."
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

                    st.success(
                        "回答完成 / Đã hoàn thành câu trả lời"
                    )

                    show_bilingual(answer)

                    show_sources(
                        book_results,
                        internet_results,
                    )

                except Exception as exc:
                    st.error(
                        "请求失败 / Yêu cầu thất bại"
                    )
                    st.code(str(exc))


# =====================================================
# 14. IMAGE QUESTION SOLVING / 图片题目求解
# =====================================================

with tab_image:
    st.subheader(
        "📷 图片题目求解 / Giải bài bằng hình ảnh"
    )

    st.markdown("""
    <p class="section-note">
    上传电气工程或配电网自动化相关题目图片。
    <br/>
    Tải lên ảnh đề bài liên quan đến kỹ thuật điện
    hoặc tự động hóa lưới điện.
    <br/>
    系统将通过 OCR 识别文字，优先检索教材，
    再使用外部资料补充。
    <br/>
    Hệ thống dùng OCR nhận dạng chữ, ưu tiên tra cứu giáo trình,
    sau đó mới dùng nguồn bên ngoài để bổ sung.
    </p>
    """, unsafe_allow_html=True)

    uploaded_image = st.file_uploader(
        "上传题目图片 / Tải ảnh đề bài lên",
        type=["png", "jpg", "jpeg", "webp"],
        key="question_image",
    )

    if uploaded_image is not None:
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
                "Đang nhận dạng chữ trong ảnh và tra cứu tài liệu..."
            ):
                try:
                    image_text = ocr_image(image)

                    if not image_text.strip():
                        raise RuntimeError(
                            "未能从图片中识别出文字，请上传更清晰的图片。\n"
                            "Không nhận dạng được chữ trong ảnh. "
                            "Vui lòng tải lên ảnh rõ nét hơn."
                        )

                    st.markdown(
                        "**OCR识别结果 / Nội dung nhận dạng OCR：**"
                    )

                    st.text_area(
                        "识别出的题目内容 / Nội dung đề bài nhận dạng được",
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
# 15. KNOWLEDGE LIBRARY / 资料库管理
# =====================================================

with tab_library:
    st.subheader(
        "📚 资料库管理 / Quản lý kho tài liệu"
    )

    st.markdown("""
    上传教材 PDF，系统会自动提取文字。
    扫描版 PDF 会尝试使用 OCR 识别。

    Tải lên giáo trình PDF, hệ thống sẽ tự động trích xuất văn bản.
    Với PDF scan, hệ thống sẽ thử nhận dạng bằng OCR.
    """)

    st.info("""
    教材是 AI 回答专业问题时的优先依据。
    外部网络资料仅用于补充教材没有涉及或尚不完整的内容。

    Giáo trình là nguồn ưu tiên khi AI trả lời câu hỏi chuyên ngành.
    Tài liệu Internet chỉ dùng để bổ sung phần sách chưa đề cập hoặc chưa đầy đủ.
    """)

    uploaded_pdfs = st.file_uploader(
        "选择教材 PDF 文件（可多选） / "
        "Chọn file giáo trình PDF (có thể chọn nhiều file)",
        type=["pdf"],
        accept_multiple_files=True,
        key="library_upload",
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
            new_chunks = st.session_state.knowledge_chunks.copy()

            for pdf_file in uploaded_pdfs:
                filename = pdf_file.name
                pdf_bytes = pdf_file.getvalue()

                file_hash = hashlib.sha256(
                    pdf_bytes
                ).hexdigest()

                already_added = any(
                    item.get("file_hash") == file_hash
                    for item in new_chunks
                )

                if already_added:
                    st.warning(
                        f"{filename} 已经导入，跳过重复文件。\n"
                        f"{filename} đã được nhập, bỏ qua file trùng lặp."
                    )
                    continue

                st.write(
                    f"正在导入 / Đang nhập: **{filename}**"
                )

                progress = st.progress(0)

                try:
                    extracted_chunks = process_pdf(
                        pdf_bytes,
                        filename,
                        progress,
                    )

                    for item in extracted_chunks:
                        item["file_hash"] = file_hash

                    if not extracted_chunks:
                        st.warning(
                            f"{filename} 没有提取到有效文字。"
                            "请检查 PDF 是否为扫描版，以及 OCR 是否正常。"
                            f"\n{filename} không trích xuất được văn bản. "
                            "Hãy kiểm tra PDF và OCR."
                        )
                        continue

                    new_chunks.extend(extracted_chunks)

                    st.success(
                        f"{filename} 导入完成，共建立 "
                        f"{len(extracted_chunks)} 个知识片段。\n"
                        f"Đã nhập {filename}, tạo được "
                        f"{len(extracted_chunks)} đoạn kiến thức."
                    )

                except Exception as exc:
                    st.error(
                        f"{filename} 导入失败 / Nhập thất bại：{exc}"
                    )

            st.session_state.knowledge_chunks = new_chunks
            save_knowledge_base(new_chunks)

            st.success(
                "知识库更新完成！ / Đã cập nhật kho kiến thức!"
            )

            st.rerun()

    st.divider()

    st.markdown(
        "### 已导入的教材 / Giáo trình đã nhập"
    )

    chunks = st.session_state.knowledge_chunks

    if not chunks:
        st.warning(
            "当前知识库为空，请先上传教材 PDF。\n"
            "Kho kiến thức hiện đang trống. Vui lòng tải giáo trình PDF lên."
        )

    else:
        book_names = sorted(set(
            item["book"] for item in chunks
        ))

        for book in book_names:
            book_chunks = [
                item for item in chunks
                if item["book"] == book
            ]

            pages = sorted(set(
                item["page"] for item in book_chunks
            ))

            col1, col2, col3 = st.columns([5, 2, 2])

            with col1:
                st.write(f"📘 **{book}**")

            with col2:
                st.write(
                    f"{len(book_chunks)} 个片段\n"
                    f"{len(book_chunks)} đoạn kiến thức"
                )

            with col3:
                st.write(
                    f"{len(pages)} 个页面\n"
                    f"{len(pages)} trang"
                )

            if st.button(
                f"删除 / Xóa：{book}",
                key="delete_" + hashlib.md5(
                    book.encode("utf-8")
                ).hexdigest(),
            ):
                st.session_state.knowledge_chunks = [
                    item for item in chunks
                    if item["book"] != book
                ]

                save_knowledge_base(
                    st.session_state.knowledge_chunks
                )

                st.success(
                    "教材已从知识库删除。 / "
                    "Đã xóa giáo trình khỏi kho kiến thức."
                )

                st.rerun()

            st.divider()

        st.caption("""
        提示：删除教材会同时删除该教材建立的所有知识片段。

        Lưu ý: Xóa giáo trình cũng sẽ xóa toàn bộ các đoạn kiến thức
        được tạo từ giáo trình đó.
        """)


# =====================================================
# 16. FOOTER / 页面底部
# =====================================================

st.divider()

st.markdown("""
<p style="text-align:center;color:#526780;font-size:13px;line-height:1.8;">
⚡ 配电网自动化技术智能体<br/>
Trợ lý AI kỹ thuật tự động hóa lưới điện phân phối<br/>
Powered by GLM-4.7-Flash
</p>
""", unsafe_allow_html=True)
