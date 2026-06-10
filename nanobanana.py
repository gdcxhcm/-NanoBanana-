# /// script
# dependencies = [
#  "gradio>=4.0.0",
#  "pillow>=10.0.0",
#  "requests>=2.31.0",
# ]
# ///

import os
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"
os.environ["HTTP_PROXY"] = ""
os.environ["HTTPS_PROXY"] = ""
os.environ["http_proxy"] = ""
os.environ["https_proxy"] = ""

# Monkeypatch httpx to not use Windows system proxy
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
from typing import Optional

def _load_api_key() -> str:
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

# 阿里云 DashScope API 配置
DASHSCOPE_API_KEY: str = _load_api_key()
DASHSCOPE_BASE_URL: str = "https://dashscope.aliyuncs.com"
OUTPUT_DIR: str = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 可用模型列表
MODELS = [
    "wanx2.1-t2i-turbo",
    "wanx2.1-t2i-plus",
    "wanx-v1",
]

def image_to_base64_data_uri(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return f"data:image/png;base64,{encoded}"

def download_image(url: str) -> Optional[Image.Image]:
    try:
        resp = requests.get(url, timeout=30)
        if resp.status_code == 200:
            return Image.open(io.BytesIO(resp.content))
    except Exception as e:
        print(f"下载图片失败: {e}")
    return None

def synthesize(prompt: str, input_image: Optional[Image.Image], model: str) -> Optional[Image.Image]:
    if not prompt or not prompt.strip():
        gr.Warning("请输入提示词")
        return None

    print(f">>> 模型: {model}, 提示词: {prompt[:50]}...")

    headers = {
        "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
        "Content-Type": "application/json",
        "X-DashScope-Async": "enable",
    }

    # 构造 input
    api_input = {"prompt": prompt}
    if input_image is not None:
        print(">>> 检测到参考图，启用图生图模式")
        api_input["ref_image"] = image_to_base64_data_uri(input_image)

    payload = {
        "model": model,
        "input": api_input,
        "parameters": {
            "size": "1024*1024",
            "n": 1,
        },
    }

    try:
        # Step 1: 创建异步任务
        create_url = f"{DASHSCOPE_BASE_URL}/api/v1/services/aigc/text2image/image-synthesis"
        resp = requests.post(create_url, headers=headers, json=payload, timeout=30)

        if resp.status_code != 200:
            err = resp.json().get("message", resp.text)
            gr.Error(f"创建任务失败: {err}")
            return None

        task_id = resp.json()["output"]["task_id"]
        print(f">>> 任务已创建: {task_id}")

        # Step 2: 轮询任务状态
        task_url = f"{DASHSCOPE_BASE_URL}/api/v1/tasks/{task_id}"
        for _ in range(120):  # 最多等 120 秒
            time.sleep(1)
            r = requests.get(task_url, headers={"Authorization": f"Bearer {DASHSCOPE_API_KEY}"})
            if r.status_code != 200:
                continue

            data = r.json()
            status = data["output"]["task_status"]

            if status == "SUCCEEDED":
                results = data["output"].get("results", [])
                if results:
                    img_url = results[0].get("url", "")
                    print(f">>> 生成成功: {img_url[:80]}...")
                    image = download_image(img_url)
                    if image:
                        # 保存到本地
                        timestamp = int(time.time())
                        save_path = os.path.join(OUTPUT_DIR, f"wanx_{timestamp}.png")
                        image.save(save_path)
                        print(f">>> 已保存: {save_path}")
                    return image
                else:
                    gr.Error("任务完成但无图片结果")
                    return None

            elif status == "FAILED":
                err_msg = data["output"].get("message", "未知错误")
                gr.Error(f"生成失败: {err_msg}")
                return None

            elif status in ("PENDING", "RUNNING"):
                continue

        gr.Error("任务超时，请稍后重试")
        return None

    except requests.exceptions.Timeout:
        gr.Error("请求超时，请稍后重试")
        return None
    except Exception as e:
        import traceback
        traceback.print_exc()
        gr.Error(f"发生未知错误: {str(e)}")
        return None

# Gradio 界面
with gr.Blocks(title="通义万相 图片生成") as app:
    gr.Markdown("# 通义万相 AI 图片生成")
    gr.Markdown("基于阿里云 DashScope 通义万相模型，支持文生图与图生图。")

    with gr.Row():
        with gr.Column():
            prompt_input = gr.Textbox(
                label="提示词 (Prompt)",
                placeholder="例如：一只坐在窗边的橘猫，阳光洒落，宫崎骏风格",
                lines=3,
            )
            model_input = gr.Dropdown(
                label="模型",
                choices=MODELS,
                value=MODELS[0],
            )
            image_input = gr.Image(
                label="参考图（可选，用于图生图）",
                type="pil",
                height=300,
            )
            submit_btn = gr.Button("开始生成", variant="primary")

        with gr.Column():
            image_output = gr.Image(label="生成结果", format="png")

    submit_btn.click(
        fn=synthesize,
        inputs=[prompt_input, image_input, model_input],
        outputs=image_output,
    )

if __name__ == "__main__":
    app.launch(share=False, show_error=True)
