# EvoSkillBank Integration Notes

## 1. 简要
这个仓库里已经把 EvoSkillBank 接到了三个推理脚本和对应环境管理器上：
- `examples/prompt_agent/gpt4o_alfworld.py`
- `examples/prompt_agent/gpt4o_webshop.py`
- `examples/prompt_agent/gpt4o_search.py`

核心改动是把“检索-执行-轨迹沉淀-进化”串成闭环：
1. 运行前按任务描述从 SkillBank 检索可用技能。
2. 运行中把检索到的技能注入 prompt。
3. 运行后将轨迹整理为 EvoSkillBank episodes。
4. 可选触发 `evolution`，并导出合并后的 skillbank 快照。

## 2. 当前功能

### 2.1 运行时检索
在环境 manager 中支持 `use_evoskillbank`：
- `SearchEnvironmentManager`
- `AlfWorldEnvironmentManager`
- `WebshopEnvironmentManager`

每次 `reset` 会根据任务描述检索 `top_k` 技能，并在后续 prompt 中注入检索结果。

### 2.2 轨迹落盘
各 `gpt4o_*.py` 都会保存：
- `tests`：原始批次/episode 轨迹
- `raw_episodes`：按 EvoSkillBank evolution 需要整理的 episode 列表

### 2.3 可选进化
当同时开启：
- `USE_EVOSKILLBANK=1`
- `EVOSKILLBANK_ENABLE_EVOLUTION=1`

脚本会在结束后调用 `maybe_run_evoskillbank_evolution(...)`，并输出：
- 演化结果文件（由 EvoSkillBank runner 产出）
- `skillbank_active_*.json` / `skillbank_deprecated_*.json` / `skillbank_all_*.json`
- `evolution_summary_*.json`

## 3. 输出目录结构
默认根目录：
- `logs/alfworld/evoskillbank/`
- `logs/webshop/evoskillbank/`
- `logs/search/evoskillbank/`

每次运行创建：
- `run_outputs_<timestamp>/run_log_<timestamp>.log`
- `run_outputs_<timestamp>/trajectory_<timestamp>.json`
- （若开启 evolution）`run_outputs_<timestamp>/evolution_summary_<timestamp>.json`

## 4. 怎么用

### 4.1 基础环境变量
```bash
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=...
export CHAT_MODEL=...
```

### 4.2 EvoSkillBank 开关
```bash
export USE_EVOSKILLBANK=1
export EVOSKILLBANK_ENABLE_EVOLUTION=1
```

### 4.3 常用 EvoSkillBank 参数
```bash
export EVOSKILLBANK_PROJECT_DIR=EvoSkillBank
export EVOSKILLBANK_SKILLS_JSON_PATH=EvoSkillBank/skillbank.json
export EVOSKILLBANK_TOP_K=5
export EVOSKILLBANK_RESET_ON_INIT=1

# 可选：覆盖默认数据库与索引路径
export EVOSKILLBANK_SQLITE_PATH=logs/custom/skillbank.db
export EVOSKILLBANK_FAISS_INDEX_PATH=logs/custom/skillbank.faiss
export EVOSKILLBANK_FAISS_META_PATH=logs/custom/skillbank_faiss_meta.json
```

### 4.4 运行脚本
```bash
# AlfWorld
python3 examples/prompt_agent/gpt4o_alfworld.py

# WebShop
python3 examples/prompt_agent/gpt4o_webshop.py

# Search
python3 examples/prompt_agent/gpt4o_search.py
```

## 5. 可选：把合并后的 skillbank 回写到技能 JSON
如果希望每轮进化后直接覆盖 `EVOSKILLBANK_SKILLS_JSON_PATH`：
```bash
export EVOSKILLBANK_OVERWRITE_SKILLS_JSON=1
```

## 6. 关键实现位置
- 环境 manager 接入：`agent_system/environments/env_manager.py`
- EvoSkillBank 适配层：`agent_system/memory/evoskillbank_memory.py`
- 三个运行脚本：`examples/prompt_agent/gpt4o_alfworld.py`、`examples/prompt_agent/gpt4o_webshop.py`、`examples/prompt_agent/gpt4o_search.py`

## 7. 备注
- 本文件是新增的 `Readme.md`，不会替换原有 `README.md`。
- 如果 evolution 没有执行，优先检查两个开关：`USE_EVOSKILLBANK` 和 `EVOSKILLBANK_ENABLE_EVOLUTION`。
