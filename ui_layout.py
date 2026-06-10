import os
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"
os.environ["HTTP_PROXY"] = ""
os.environ["HTTPS_PROXY"] = ""
os.environ["http_proxy"] = ""
os.environ["https_proxy"] = ""

import httpx
_original_client_init = httpx.Client.__init__
def _patched_init(self, *args, **kwargs):
    kwargs.setdefault("proxy", None)
    kwargs.setdefault("trust_env", False)
    _original_client_init(self, *args, **kwargs)
httpx.Client.__init__ = _patched_init
_original_async_client_init = httpx.AsyncClient.__init__
def _patched_async_init(self, *args, **kwargs):
    kwargs.setdefault("proxy", None)
    kwargs.setdefault("trust_env", False)
    _original_async_client_init(self, *args, **kwargs)
httpx.AsyncClient.__init__ = _patched_async_init

import gradio as gr
import requests
import base64
from PIL import Image
import io
import time
import json
from typing import Optional, Tuple

# =============================================
# API 配置
# =============================================
def _load_api_key() -> str:
    """优先从环境变量读取，否则从 .env 文件读取"""
    key = os.environ.get("DASHSCOPE_API_KEY", "")
    if key:
        return key
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("DASHSCOPE_API_KEY="):
                    return line.split("=", 1)[1].strip()
    return ""

API_KEY = _load_api_key()
BASE_URL = "https://dashscope.aliyuncs.com"
LLM_MODEL = "qwen-turbo"          # 意图识别
LLM_MODEL_STRONG = "qwen-max"     # 提示词生成
IMAGE_MODEL = "wanx2.1-t2i-turbo"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================
# LLM 调用
# =============================================
def call_llm(messages: list, model: str = LLM_MODEL, temperature: float = 0.7) -> str:
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    resp = requests.post(
        f"{BASE_URL}/compatible-mode/v1/chat/completions",
        headers=headers, json=payload, timeout=60,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"LLM 调用失败: {resp.status_code} - {resp.text}")
    return resp.json()["choices"][0]["message"]["content"]

# =============================================
# 意图识别
# =============================================
INTENT_SYSTEM = """你是一个文本意图分类器。分析用户输入，判断属于哪种类型，只输出 JSON：

{
  "intent": "direct_drawing",
  "reason": "简要说明"
}

intent 可选值：
- "direct_drawing": 用户直接给出了绘图指令或图片描述，例如"画一只猫"、"a cyberpunk city at night"
- "article_illustration": 用户输入是教程/文章/知识段落，需要从中提取关键场景来配图

注意：
- 即使用户输入是中文绘图指令，也归为 direct_drawing
- 只有真正的教程、科普、说明类文本才归为 article_illustration"""

def identify_intent(user_text: str) -> Tuple[str, str]:
    """返回 (intent_label, status_text)"""
    if not user_text or not user_text.strip():
        return "未识别意图", "输入为空，请先输入文本"

    try:
        resp = call_llm([
            {"role": "system", "content": INTENT_SYSTEM},
            {"role": "user", "content": user_text},
        ], model=LLM_MODEL, temperature=0.1)

        # 尝试解析 JSON
        resp = resp.strip()
        if resp.startswith("```"):
            resp = resp.split("\n", 1)[1].rsplit("```", 1)[0]
        data = json.loads(resp)
        intent = data.get("intent", "unknown")
        reason = data.get("reason", "")

        if intent == "direct_drawing":
            return "🎨 直接绘图指令", f"意图：直接绘图 | {reason}"
        elif intent == "article_illustration":
            return "📖 文章配图请求", f"意图：文章配图 | {reason}"
        else:
            return "❓ 无法判断", f"意图不明确：{reason}"
    except Exception as e:
        return "⚠️ 识别出错", f"意图识别失败：{str(e)}"

# =============================================
# 提示词生成
# =============================================
DEFAULT_SYSTEM_PROMPT = """你是一位专业的 AI 绘画提示词工程师。根据用户提供的文章内容，生成一个高质量的英文绘画提示词。

要求：
1. 使用英文输出，便于生图模型理解
2. 描述清晰的画面构图、视觉风格、色彩基调
3. 适合文生图，避免抽象概念
4. 长度控制在 50-150 词
5. 仅输出提示词本身，不加任何解释"""

def generate_image_prompt(user_text: str, system_prompt: str, intent_label: str) -> str:
    """根据意图和文本生成生图提示词"""
    if "直接绘图" in intent_label:
        # 直接绘图：把用户输入翻译/优化为英文提示词
        messages = [
            {"role": "system", "content": "你是一个绘画提示词优化器。将用户的绘图指令转换为高质量的英文提示词（50-150词），仅输出提示词本身。"},
            {"role": "user", "content": user_text},
        ]
    else:
        # 文章配图：根据系统约束生成提示词
        sys_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"为以下内容生成配图提示词：\n{user_text}"},
        ]

    try:
        return call_llm(messages, model=LLM_MODEL_STRONG, temperature=0.8)
    except Exception as e:
        return f"[提示词生成失败: {e}]"

# =============================================
# 图片生成（通义万相异步 API）
# =============================================
def call_wanx(prompt: str, ref_image_path: Optional[str] = None) -> Optional[Image.Image]:
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "X-DashScope-Async": "enable",
    }

    api_input = {"prompt": prompt}

    if ref_image_path:
        with open(ref_image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()
        api_input["ref_image"] = f"data:image/png;base64,{img_b64}"

    payload = {
        "model": IMAGE_MODEL,
        "input": api_input,
        "parameters": {"size": "1024*1024", "n": 1},
    }

    # 创建任务
    resp = requests.post(
        f"{BASE_URL}/api/v1/services/aigc/text2image/image-synthesis",
        headers=headers, json=payload, timeout=30,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"创建任务失败: {resp.json().get('message', resp.text)}")

    task_id = resp.json()["output"]["task_id"]

    # 轮询
    for _ in range(120):
        time.sleep(1)
        r = requests.get(
            f"{BASE_URL}/api/v1/tasks/{task_id}",
            headers={"Authorization": f"Bearer {API_KEY}"},
        )
        if r.status_code != 200:
            continue
        data = r.json()
        status = data["output"]["task_status"]
        if status == "SUCCEEDED":
            results = data["output"].get("results", [])
            if results:
                img_url = results[0].get("url", "")
                img_resp = requests.get(img_url, timeout=30)
                return Image.open(io.BytesIO(img_resp.content))
        elif status == "FAILED":
            raise RuntimeError(data["output"].get("message", "任务失败"))

    raise TimeoutError("图片生成超时")

# =============================================
# Gradio 事件处理
# =============================================
def on_identify_intent(user_text: str):
    """识别意图按钮回调"""
    label, status = identify_intent(user_text)

    is_article = "文章配图" in label
    return (
        label,                                           # intent_status
        gr.update(interactive=is_article, value=DEFAULT_SYSTEM_PROMPT if is_article else ""),  # system_prompt
        gr.update(interactive=is_article),               # confirm_prompt_btn
        "",                                               # generation_prompt (清空)
        gr.update(interactive=False),                     # generate_btn
    )

def on_confirm_prompt(user_text: str, system_prompt: str, intent_status: str):
    """确认生成提示词按钮回调"""
    prompt = generate_image_prompt(user_text, system_prompt, intent_status)
    return (
        prompt,                               # generation_prompt
        gr.update(interactive=True),           # generate_btn
    )

def on_generate(generation_prompt: str, ref_image_path: Optional[str]):
    """生成图片按钮回调"""
    if not generation_prompt or not generation_prompt.strip():
        return None
    try:
        image = call_wanx(generation_prompt.strip(), ref_image_path or None)
        return image
    except Exception as e:
        gr.Error(str(e))
        return None

# =============================================
# 界面
# =============================================
with gr.Blocks(title="LLM 驱动的文生图全流程工具") as demo:

    gr.Markdown("# LLM 驱动的文生图全流程工具")

    with gr.Row():
        with gr.Column(scale=6):
            input_text = gr.Textbox(
                label="输入文本（教程段落 / 绘图指令）",
                lines=6,
                placeholder="请输入需要配图的教程文本或直接绘图指令...",
            )

            identify_intent_btn = gr.Button(value="识别意图", interactive=True)

            intent_status = gr.Textbox(
                label="意图类型 / 处理状态",
                lines=2,
                interactive=False,
                value="未识别意图",
            )

            system_prompt = gr.Textbox(
                label="System Prompt（仅文章配图意图可编辑）",
                lines=4,
                interactive=False,
                placeholder="LLM 生成提示词的约束规则...",
            )

            confirm_prompt_btn = gr.Button(
                value="确认生成生图提示词",
                interactive=False,
            )

            generation_prompt = gr.Textbox(
                label="生图提示词（可编辑）",
                lines=3,
                interactive=True,
                value="",
                placeholder="生成的英文生图提示词将显示在此，支持手动修改...",
            )

        with gr.Column(scale=4):
            ref_image = gr.Image(
                label="参考图（可选，图生图）",
                type="filepath",
                height=300,
            )

            generate_btn = gr.Button(
                value="生成图片",
                interactive=False,
            )

            result_image = gr.Image(
                label="生成结果",
                type="pil",
                height=300,
                interactive=False,
            )

    # ---- 事件绑定 ----
    identify_intent_btn.click(
        fn=on_identify_intent,
        inputs=[input_text],
        outputs=[intent_status, system_prompt, confirm_prompt_btn, generation_prompt, generate_btn],
    )

    confirm_prompt_btn.click(
        fn=on_confirm_prompt,
        inputs=[input_text, system_prompt, intent_status],
        outputs=[generation_prompt, generate_btn],
    )

    generate_btn.click(
        fn=on_generate,
        inputs=[generation_prompt, ref_image],
        outputs=[result_image],
    )

if __name__ == "__main__":
    demo.launch()
