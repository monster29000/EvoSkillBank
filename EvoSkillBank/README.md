# EvoSkillBank Project

本项目将原先的单文件 Demo 重构为可运行的项目形态，保留原始能力并提升可维护性。

## 目录结构

- `evoskill_singlefile.py`: 主流程与核心算法（已重构为类驱动）
- `skillbank_governance.py`: SkillBank 治理框架
- `prompt.py`: 所有 LLM 提示词统一管理
- `main.py`: 项目入口
- `skillbank.json`: 初始 SkillBank
- `raw_episodes.json`: 初始轨迹输入
- `results/`: 运行输出目录（每次运行会生成 `run_outputs_时间戳/`）

## 关键重构点

1. 输出目录统一到 `results/run_outputs_YYYYMMDD_HHMMSS/`。
2. `evoskill_singlefile.py` 与 `skillbank_governance.py` 中的所有 LLM prompts 已迁移到 `prompt.py`。
3. 原主流程拆分为：
   - `SkillEvolutionRunner.evolution()`：（distill + aggregate + generate&promote）
   - 类外 `main()`：导出最终 skillbank 快照与 summary
4. 新增项目入口 `main.py`，可直接启动流程。

## 安装依赖

```bash
pip install -r requirements.txt
```

## 运行

```bash
python3 main.py
```

## 环境变量

- `export OPENAI_API_KEY="XXXXXXX"`
- `export OPENAI_BASE_URL="https://XXXX"`
- `export CHAT_MODEL="XXX_model"`

若未设置可使用代码中的默认值。
