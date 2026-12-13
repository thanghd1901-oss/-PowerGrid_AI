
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
            temperature=0.5,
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
# 3. OCR ENGINE / OCR 识别引擎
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
# 4. KNOWLEDGE BASE / 教材知识库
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
        # Ưu tiên trích xuất văn bản có sẵn trong PDF
        text = page.get_text("text").strip()

        # 如果是扫描版 PDF，则尝试 OCR
        # Nếu là PDF scan thì thử nhận dạng OCR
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
【参考资料 {index}】
书名：{item['book']}
PDF页码：{item['page']}
内容：
{item['text']}
"""
        )

    return "\n\n".join(context)


# 每个 Streamlit 会话初始化知识库
# Khởi tạo kho tài liệu cho mỗi phiên Streamlit
if "knowledge_chunks" not in st.session_state:
    st.session_state.knowledge_chunks = load_knowledge_base()


# =====================================================
# 5. PROMPTS / AI 提示词
# =====================================================

def prompt_for_question(question, knowledge_context):
    return f"""
你是一名专业的配电网自动化技术专家和大学电气工程教师。

请回答用户的问题：
{question}

以下是从用户上传的教材中检索到的参考资料：
-------------------------
{knowledge_context}
-------------------------

回答要求：
1. 优先依据参考资料回答问题。
2. 不得编造教材中没有出现的内容。
3. 如果参考资料没有涉及问题，请明确说明：
   “当前教材中没有检索到足够的相关内容。”
   可以在此基础上补充一般专业知识，但必须标明是补充知识。
4. 如果使用了教材内容，在相关段落后标明书名和PDF页码。
5. 中文部分使用规范、自然的简体中文。
6. 越南语部分必须完整翻译中文答案，不得遗漏。
7. 先解释概念，再说明原理和实际用途。
8. 计算题写出公式、代入过程、单位和最终结果。
9. 不确定的信息要明确说明，不要编造。
10. 不要把 OCR 识别或推测的内容冒充教材原文。

严格按以下格式输出：

【中文回答】
完整中文答案

【越南语翻译】
完整越南语翻译
"""


def prompt_for_image(image_text, knowledge_context):
    return f"""
你是一名专业的电气工程和配电网自动化技术教师。

用户上传了一张题目图片。OCR识别到的文字如下：

【图片识别文字】
{image_text}

以下是从教材中检索到的参考资料：
-------------------------
{knowledge_context}
-------------------------

请完成：
1. 根据识别出的文字还原题目。
2. 说明考查的知识点。
3. 优先依据教材内容解答。
4. 给出详细解题步骤。
5. 计算题列出公式、代入过程、单位和结果。
6. 如果OCR内容不完整或无法识别，明确指出。
7. 如果教材没有相关内容，明确说明，不要编造教材来源。
8. 如果使用教材内容，在相关段落后标明书名和PDF页码。
9. 先用简体中文完整作答，再提供完整越南语翻译。
10. 不要假装看到了 OCR 未能识别的电路图或示意图。

严格使用：

【中文回答】
中文答案

【越南语翻译】
越南语完整翻译
"""


# =====================================================
# 6. DISPLAY ANSWERS / 显示双语答案
# =====================================================

def show_bilingual(answer):
    marker_cn = "【中文回答】"
    marker_vi = "【越南语翻译】"

    if marker_cn not in answer or marker_vi not in answer:
        st.warning(
            "AI 返回格式不完整，以下显示原始回答。\n"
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


def show_sources(results):
    if not results:
        st.info(
            "本次回答没有检索到可用的教材片段。\n\n"
            "Lần trả lời này không tìm thấy nội dung giáo trình phù hợp."
        )
        return

    with st.expander(
        "📚 查看本次回答使用的教材资料 / "
        "Xem tài liệu giáo trình được sử dụng"
    ):
        for index, item in enumerate(results, 1):
            st.markdown(
                f"**{index}. {item['book']} — "
                f"PDF第 {item['page']} 页 / Trang {item['page']}**"
            )
            st.write(item["text"])
            st.divider()


# =====================================================
# 7. STYLING / 页面样式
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
# 8. SIDEBAR / 侧边栏
# =====================================================

with st.sidebar:
    st.markdown("## ⚡ 配电网 AI 助手")
    st.markdown("### Trợ lý AI lưới điện phân phối")

    st.divider()

    st.markdown("### 系统信息 / Thông tin hệ thống")

    st.write("**当前模型 / Mô hình hiện tại**")
    st.code(MODEL_NAME)

    st.caption(
        "系统版本：3.1 / Phiên bản hệ thống: 3.1"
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
# 9. HEADER / 页面标题
# =====================================================

st.markdown("""
<div class="hero">
    <h1>⚡ 配电网自动化技术智能体</h1>
    <p>
        Trợ lý AI kỹ thuật tự động hóa lưới điện phân phối
    </p>
    <p>
        专业知识问答 · 图片题目识别 · 教材知识库检索
        <br/>
        Hỏi đáp chuyên ngành · Nhận dạng đề bài bằng ảnh · Tra cứu giáo trình
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 10. MAIN TABS / 主功能区
# =====================================================

tab_qa, tab_image, tab_library = st.tabs([
    "💬 智能问答 / Hỏi đáp",
    "📷 图片题目求解 / Giải bài bằng ảnh",
    "📚 资料库管理 / Quản lý tài liệu",
])


# =====================================================
# 11. TEXT Q&A / 智能问答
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
    系统将优先检索已上传的教材资料。
    <br/>
    Hệ thống sẽ ưu tiên tra cứu nội dung trong giáo trình đã tải lên.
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
                "正在检索教材并分析问题...\n"
                "Đang tra cứu giáo trình và phân tích câu hỏi..."
            ):
                try:
                    results = search_knowledge(
                        question,
                        st.session_state.knowledge_chunks,
                        top_k=5,
                    )

                    knowledge_context = build_knowledge_context(
                        results
                    )

                    answer = call_glm([
                        {
                            "role": "user",
                            "content": prompt_for_question(
                                question,
                                knowledge_context,
                            ),
                        }
                    ])

                    st.success(
                        "回答完成 / Đã hoàn thành câu trả lời"
                    )

                    show_bilingual(answer)
                    show_sources(results)

                except Exception as exc:
                    st.error(
                        "请求失败 / Yêu cầu thất bại"
                    )
                    st.code(str(exc))


# =====================================================
# 12. IMAGE QUESTION SOLVING / 图片题目求解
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
    系统将通过 OCR 识别文字，再结合教材内容进行解答。
    <br/>
    Hệ thống sử dụng OCR để nhận dạng chữ,
    sau đó kết hợp giáo trình để giải bài.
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
                "正在识别图片文字并检索教材...\n"
                "Đang nhận dạng chữ trong ảnh và tra cứu giáo trình..."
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

                    results = search_knowledge(
                        image_text,
                        st.session_state.knowledge_chunks,
                        top_k=5,
                    )

                    knowledge_context = build_knowledge_context(
                        results
                    )

                    answer = call_glm([
                        {
                            "role": "user",
                            "content": prompt_for_image(
                                image_text,
                                knowledge_context,
                            ),
                        }
                    ])

                    st.success(
                        "识别与解答完成 / Đã nhận dạng và giải xong"
                    )

                    show_bilingual(answer)
                    show_sources(results)

                except Exception as exc:
                    st.error(
                        "图片识别或解答失败 / Nhận dạng hoặc giải ảnh thất bại"
                    )
                    st.code(str(exc))


# =====================================================
# 13. KNOWLEDGE LIBRARY / 资料库管理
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
    建议先上传两本教材。扫描版 PDF 处理可能需要较长时间。

    Nên tải lên hai cuốn giáo trình trước.
    PDF scan có thể cần nhiều thời gian để xử lý.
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
# 14. FOOTER / 页面底部
# =====================================================

st.divider()

st.markdown("""
<p style="text-align:center;color:#526780;font-size:13px;line-height:1.8;">
⚡ 配电网自动化技术智能体<br/>
Trợ lý AI kỹ thuật tự động hóa lưới điện phân phối<br/>
Powered by GLM-4.7-Flash
</p>
""", unsafe_allow_html=True)
