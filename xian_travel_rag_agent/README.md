# 西安旅游 RAG Agent 助手

一个面向西安旅行场景的完整大模型应用：Streamlit 前端 + FastAPI 后端 + LangChain + RAG + Agent + SQLite 历史记录。用户询问西安景点时，系统会检索本地知识库，调用景点查询和行程规划工具，再用通义千问生成简洁介绍与路线建议。

## 功能亮点

- 前端使用 Streamlit，包含 `首页`、`景点`、`智能问答` 三个可点击页面。
- 后端使用 FastAPI，提供景点、推荐、历史记录和 SSE 流式问答接口。
- 模型使用通义千问 `qwen3-max`，向量模型使用 `text-embedding-v4`。
- RAG 知识库来自西安市人民政府 A 级旅游景区信息表，并补充钟楼、鼓楼、回民街、大唐不夜城等城市地标。
- Agent 通过 LangChain `StructuredTool` 调用景点检索、推荐列表和行程规划工具。
- SQLite 保存对话历史，刷新页面后可恢复同一 `session_id` 下的历史记录。
- AI 回答前先显示 1 秒“思考中...”，随后流式输出回答。

## 项目结构

```text
xian_travel_rag_agent/
├── backend/
│   └── main.py
├── frontend/
│   └── streamlit_app.py
├── src/
│   ├── agent.py
│   ├── attractions.py
│   ├── config.py
│   ├── memory_store.py
│   ├── qwen_models.py
│   └── rag.py
├── data/
│   ├── attractions.json
│   └── knowledge_base.md
├── requirements.txt
└── README.md
```

## 运行方式

确保本地环境变量已经配置通义千问 API Key：

```powershell
$env:DASHSCOPE_API_KEY="你的 API Key"
```

安装依赖：

```powershell
pip install -r requirements.txt
```

启动后端：

```powershell
uvicorn backend.main:app --reload --port 8000
```

启动前端：

```powershell
streamlit run frontend/streamlit_app.py
```

如果后端端口不是 `8000`，可在启动前端前设置：

```powershell
$env:XIAN_TRAVEL_API_BASE="http://127.0.0.1:8001"
```

## 后端接口

- `GET /api/health`：健康检查。
- `GET /api/recommendations`：首页推荐景点。
- `GET /api/attractions?keyword=&level=&district=`：景点列表与筛选。
- `GET /api/history?session_id=...`：读取历史对话。
- `POST /api/chat/stream`：SSE 流式问答，事件包括 `thinking`、`token`、`done`、`error`。

## 数据来源

- 西安市人民政府：《2026年西安市A级旅游景区信息表（截至2026年2月25日）》  
  https://www.xa.gov.cn/ztzl/ztzl/lzledc/ywdc/1824366329290301442.html

补充地标数据用于问答体验增强，实时开放时间、票价、预约和演出信息请以景区官方当天公告为准。
