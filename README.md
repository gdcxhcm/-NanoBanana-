# LLM 驱动的文生图全流程工具

基于阿里云 DashScope 的 **通义千问 + 通义万相** 双模型协作图片生成应用。

## 功能概述

- **意图识别** — 千问模型自动识别用户输入是「直接绘图指令」还是「文章配图请求」
- **提示词优化** — 将中文描述转换为高质量英文生图提示词
- **文生图 / 图生图** — 通义万相异步生成，支持参考图上传

## 技术栈

| 组件 | 技术 |
|------|------|
| UI 框架 | Gradio 6.x (Blocks) |
| LLM 意图识别 | 通义千问 qwen-turbo |
| LLM 提示词生成 | 通义千问 qwen-max |
| 图片生成 | 通义万相 wanx2.1-t2i-turbo |
| API 平台 | 阿里云 DashScope |

## 快速开始

### 1. 安装依赖

```bash
pip install gradio pillow requests
```

### 2. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env，填入你的 DashScope API Key
# 获取地址：https://bailian.console.aliyun.com/
```

### 3. 启动应用

```bash
python ui_layout.py
```

打开浏览器访问 `http://127.0.0.1:7860`

## 使用流程

1. 在左侧输入文本（教程段落或绘图指令）
2. 点击「识别意图」— 千问自动判断意图类型
3. 文章配图模式可编辑 System Prompt 约束规则
4. 点击「确认生成生图提示词」— 千问生成英文 prompt
5. 可选上传参考图（右侧）
6. 点击「生成图片」— 通义万相生成结果

## 项目结构

```
├── ui_layout.py      # 主应用（完整 LLM + 生图流水线）
├── nanobanana.py     # 独立生图工具（仅通义万相）
├── .env.example      # API Key 配置模板
└── outputs/          # 生成的图片保存目录
```

## 许可证

MIT
