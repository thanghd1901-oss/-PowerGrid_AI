
import os
import base64
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

st.set_page_config(
    page_title="配电网自动化技术智能体",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_NAME = "deepseek-flash"

# ---------- API ----------
def get_api_key():
    try:
        key = st.secrets.get("DEEPSEEK_API_KEY", "")
        if key:
            return key
    except Exception:
        pass
    return os.getenv("DEEPSEEK_API_KEY", "")


API_KEY = get_api_key()


def make_client():
    if not API_KEY:
        return None

    return OpenAI(
        api_key=API_KEY,
        base_url="https://api.deepseek.com",
    )


def call_deepseek(contents):
    client = make_client()

    if client is None:
        raise RuntimeError(
            "未配置 DeepSeek API Key。请在本地 .env 文件中设置 "
            "DEEPSEEK_API_KEY。"
        )

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": contents,
                }
            ],
        )

        answer = response.choices[0].message.content

        if not answer:
            raise RuntimeError("AI 未返回有效内容，请稍后重试。")

        return answer

    except Exception as exc:
        msg = str(exc)
        upper = msg.upper()

        if "401" in upper or "AUTHENTICATION" in upper:
            raise RuntimeError(
                "DeepSeek API Key 无效，请检查 .env 文件中的密钥。\n\n" + msg
            ) from exc

        if "402" in upper:
            raise RuntimeError(
                "DeepSeek API 账户余额不足，请检查账户余额。\n\n" + msg
            ) from exc

        if "429" in upper:
            raise RuntimeError(
                "DeepSeek API 请求频率达到限制，请稍后重试。\n\n" + msg
            ) from exc

        raise RuntimeError("DeepSeek API 请求失败：\n" + msg) from exc


def prompt_for_question(question):
    return f"""
你是一名专业的配电网自动化技术专家和大学电气工程教师。
请回答用户的问题：
{question}

要求：
1. 中文部分使用规范、自然的简体中文。
2. 越南语部分是中文答案的完整、准确翻译，不得遗漏内容。
3. 先解释概念，再说明原理和实际用途。
4. 计算题写出公式、代入过程、单位和最终结果。
5. 电路或电力系统题说明关键物理意义。
6. 不确定的信息要明确说明，不要编造。

严格按以下格式输出：
【中文回答】
完整中文答案

【越南语翻译】
完整越南语翻译
"""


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

    tab_cn, tab_vi = st.tabs(
        ["🇨🇳 中文回答", "🇻🇳 越南语翻译"]
    )

    with tab_cn:
        st.markdown(
            '<div class="answer-panel"><h3>🇨🇳 中文回答</h3>',
            unsafe_allow_html=True,
        )
        st.markdown(chinese)
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_vi:
        st.markdown(
            '<div class="answer-panel"><h3>🇻🇳 越南语翻译</h3>',
            unsafe_allow_html=True,
        )
        st.markdown(vietnamese)
        st.markdown("</div>", unsafe_allow_html=True)


# ---------- Styling ----------
st.markdown("""
<style>
:root { color-scheme: light; }
.stApp { background: #F3F6FB; color: #172B4D; }
.main .block-container { max-width: 1180px; padding-top: 1.6rem; padding-bottom: 3rem; }
section[data-testid="stSidebar"] { background: #E8EFF8; border-right: 1px solid #C8D7E8; }
section[data-testid="stSidebar"] * { color: #172B4D; }
.hero {
    background: linear-gradient(115deg, #124A8C, #2476C8);
    color: white; border-radius: 16px; padding: 25px 28px; margin-bottom: 22px;
}
.hero h1 { color: white !important; font-size: 30px; margin: 0 0 8px 0; }
.hero p { color: #EAF3FF !important; margin: 0; font-size: 15px; }
.section-note { color: #344B67; font-size: 15px; }
.answer-panel {
    background: #FFFFFF; border: 1px solid #C9D8EA; border-radius: 13px;
    padding: 20px 22px; min-height: 180px; box-shadow: 0 2px 8px rgba(20,55,90,.05);
}
.answer-panel h3 { color: #1555A0 !important; margin-top: 0; }
div[data-testid="stTextArea"] textarea {
    background: #FFFFFF !important; color: #172B4D !important;
    border: 1px solid #AFC2D9 !important; font-size: 16px !important;
}
div[data-testid="stFileUploader"] section { background: #FFFFFF; border: 1px dashed #91A9C5; }
.stButton button {
    background: #1765B5; color: #FFFFFF !important; border: 0;
    border-radius: 9px; font-weight: 700; min-height: 42px;
}
.stButton button:hover { background: #104B8A; color: #FFFFFF !important; }
.stTabs [data-baseweb="tab"] { color: #29445F !important; font-weight: 700; }
.stTabs [aria-selected="true"] { color: #1555A0 !important; }
.small-muted { color: #526780; font-size: 13px; }
</style>
""", unsafe_allow_html=True)


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## ⚡ 配电网 AI 助手")
    st.divider()
    st.markdown("### 系统信息")
    st.write("**当前模型**")
    st.code(MODEL_NAME)
    st.caption("系统版本：2.2")
    st.divider()
    st.markdown("### 功能")
    st.markdown(
        "- 💬 智能问答\n"
        "- 📷 图片题目求解\n"
        "- 🇨🇳 中文讲解\n"
        "- 🇻🇳 越南语翻译"
    )
    st.divider()

    if API_KEY:
        st.success("API Key 已配置")
    else:
        st.warning("尚未配置 API Key")

    st.markdown(
        '<p class="small-muted">配电网自动化技术智能体</p>',
        unsafe_allow_html=True,
    )


# ---------- Header ----------
st.markdown("""
<div class="hero">
  <h1>⚡ 配电网自动化技术智能体</h1>
  <p>专业知识问答 · 图片题目识别 · 中文讲解与越南语翻译</p>
</div>
""", unsafe_allow_html=True)


# ---------- Main features ----------
tab_qa, tab_image = st.tabs(
    ["💬 智能问答", "📷 图片题目求解"]
)


# ---------- Text Q&A ----------
with tab_qa:
    st.subheader("智能问答")

    st.markdown(
        '<p class="section-note">请输入配电网自动化、电力系统或电气工程相关问题。</p>',
        unsafe_allow_html=True,
    )

    question = st.text_area(
        "问题内容",
        placeholder="例如：什么是配电网自动化？它有哪些主要功能？",
        height=140,
        key="qa_input",
    )

    if st.button(
        "🚀 提交问题",
        key="qa_submit",
        use_container_width=True,
    ):
        if not question.strip():
            st.warning("请先输入问题。")
        else:
            with st.spinner("AI 正在分析问题，请稍候..."):
                try:
                    answer = call_deepseek(
                        prompt_for_question(question)
                    )
                    st.success("回答完成")
                    show_bilingual(answer)

                except Exception as exc:
                    st.error("请求失败")
                    st.code(str(exc))


# ---------- Image Question Solving ----------
with tab_image:
    st.subheader("图片题目求解")

    st.markdown(
        '<p class="section-note">上传电气工程或配电网自动化相关题目图片，AI 将识别题目并给出解答。</p>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "上传题目图片",
        type=["png", "jpg", "jpeg", "webp"],
    )

    if uploaded is not None:
        st.image(
            uploaded,
            caption="已上传的题目图片",
            use_container_width=True,
        )

        if st.button(
            "🔍 识别并解答",
            key="image_submit",
            use_container_width=True,
        ):
            image_prompt = """
你是一名专业的电气工程和配电网自动化技术教师。
请识别图片中的题目，并完成：
1. 尽可能准确地提取完整题目。
2. 说明考查的知识点。
3. 给出详细解题步骤。
4. 计算题列出公式、代入过程、单位和结果。
5. 电路图题分析结构、工作原理和关键参数。
6. 图片不清晰或信息不足时明确指出，不要猜测。
请先用简体中文完整作答，再提供完整越南语翻译。
严格使用：
【中文回答】
中文答案
【越南语翻译】
越南语完整翻译
"""

            with st.spinner("AI 正在识别图片并分析题目..."):
                try:
                    image_bytes = uploaded.getvalue()
                    mime_type = uploaded.type or "image/jpeg"

                    image_base64 = base64.b64encode(
                        image_bytes
                    ).decode("utf-8")

                    image_data_url = (
                        f"data:{mime_type};base64,{image_base64}"
                    )

                    image_content = [
                        {
                            "type": "text",
                            "text": image_prompt,
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": image_data_url,
                                "detail": "original",
                            },
                        },
                    ]

                    answer = call_deepseek(image_content)

                    st.success("识别与解答完成")
                    show_bilingual(answer)

                except Exception as exc:
                    st.error("图片识别或解答失败")
                    st.code(str(exc))


# ---------- Footer ----------
st.divider()

st.markdown(
    '<p style="text-align:center;color:#526780;font-size:13px;">'
    '⚡ 配电网自动化技术智能体 · Powered by DeepSeek API'
    '</p>',
    unsafe_allow_html=True,
)
