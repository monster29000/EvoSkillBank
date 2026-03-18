# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import json
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Any, Dict, List, Optional


class EvoSkillBankMemory:
    """
    Adapter around EvoSkillBank's SkillBankStore interface.

    Supported operations are intentionally limited to:
    1) store.retrieve(...)
    2) SkillEvolutionRunner(...).evolution(episodes)
    """

    def __init__(
        self,
        sqlite_path: str,
        task_family: str,
        top_k: int = 6,
        evoskillbank_dir: str = "EvoSkillBank",
        embed_model_path: Optional[str] = None,
        faiss_index_path: Optional[str] = None,
        faiss_meta_path: Optional[str] = None,
        skills_json_path: Optional[str] = None,
        reset_on_init: bool = True,
    ):
        self.task_family = task_family
        self.top_k = top_k
        self.embed_model_path = embed_model_path
        self.sqlite_path = sqlite_path

        self.evoskillbank_dir = os.path.abspath(evoskillbank_dir)
        if not os.path.isdir(self.evoskillbank_dir):
            raise FileNotFoundError(
                f"EvoSkillBank directory not found: {self.evoskillbank_dir}"
            )
        if self.evoskillbank_dir not in sys.path:
            sys.path.insert(0, self.evoskillbank_dir)

        from skillbank_governance import SkillBankStore

        os.makedirs(os.path.dirname(os.path.abspath(sqlite_path)), exist_ok=True)
        sqlite_abs = os.path.abspath(sqlite_path)
        sqlite_dir = os.path.dirname(sqlite_abs)
        sqlite_stem = os.path.splitext(os.path.basename(sqlite_abs))[0]
        default_faiss_index = os.path.join(sqlite_dir, f"{sqlite_stem}.faiss")
        default_faiss_meta = os.path.join(sqlite_dir, f"{sqlite_stem}_faiss_meta.json")

        self.store = SkillBankStore(
            sqlite_path=sqlite_path,
            embed_model_path=embed_model_path,
            faiss_index_path=faiss_index_path or default_faiss_index,
            faiss_meta_path=faiss_meta_path or default_faiss_meta,
            reset_on_init=reset_on_init,
        )
        self._bootstrap_initial_skills(skills_json_path)

    def _bootstrap_initial_skills(self, skills_json_path: Optional[str]):
        if not skills_json_path:
            return

        resolved = skills_json_path
        if not os.path.isabs(resolved):
            if os.path.exists(resolved):
                resolved = os.path.abspath(resolved)
            else:
                resolved = os.path.join(self.evoskillbank_dir, resolved)

        if not os.path.exists(resolved):
            print(f"[EvoSkillBankMemory] initial skills file not found: {resolved}")
            return

        with open(resolved, "r", encoding="utf-8") as f:
            initial_skills = json.load(f)
        if isinstance(initial_skills, list) and initial_skills:
            # Always upsert bootstrap skills on init so JSON changes (e.g. task_family)
            # are reflected in sqlite and FAISS is rebuilt accordingly.
            self.store.insert_initial_skills(initial_skills)
            print(
                f"[EvoSkillBankMemory] bootstrapped skillbank with {len(initial_skills)} skills "
                f"from {resolved}"
            )

    def retrieve(
        self,
        task_description: str,
        top_k: Optional[int] = None,
        task_family: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        skills = self.store.retrieve(
            query=task_description,
            task_family=task_family or self.task_family,
            top_k=top_k or self.top_k,
        )
        return {
            "task_family": task_family or self.task_family,
            "skills": skills,
        }

    def format_for_prompt(self, retrieved_memories: Dict[str, Any]) -> str:
        skills = retrieved_memories.get("skills", [])
        if not skills:
            return "No relevant skills retrieved from EvoSkillBank."

        lines = ["### Retrieved Skills"]
        for skill in skills:
            title = skill.get("title", "").strip()
            principle = skill.get("principle", "").strip()
            when_to_use = (skill.get("when_to_use", {}) or {}).get("summary", "").strip()
            guardrails = skill.get("guardrails", []) or []
            action_skeleton = skill.get("action_skeleton", []) or []

            lines.append(f"- **{title}**: {principle}")
            if when_to_use:
                lines.append(f"  _When to use_: {when_to_use}")
            if action_skeleton:
                lines.append(f"  _Action skeleton_: {' -> '.join(action_skeleton[:4])}")
            if guardrails:
                lines.append(f"  _Guardrails_: {' | '.join(guardrails[:3])}")

        return "\n".join(lines)

    def run_evolution(
        self,
        episodes: List[Dict[str, Any]],
        out_dir: str,
        run_ts: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        if not episodes:
            return None

        from evoskill_singlefile import EmbeddingClient, LLMClient, SkillEvolutionRunner

        run_ts = run_ts or datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
        os.makedirs(out_dir, exist_ok=True)

        runner = SkillEvolutionRunner(
            store=self.store,
            llm=LLMClient(),
            embedder=EmbeddingClient(model_path=self.embed_model_path),
            out_dir=out_dir,
            run_ts=run_ts,
        )
        # self.store.set_eval_queries(runner.build_eval_query_subset(episodes))

        try:
            return asyncio.run(runner.evolution(episodes))
        except RuntimeError:
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(runner.evolution(episodes))
            finally:
                loop.close()

    def export_skillbank_snapshot(self, out_dir: str, run_ts: Optional[str] = None) -> Dict[str, str]:
        run_ts = run_ts or datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
        os.makedirs(out_dir, exist_ok=True)

        active = self.store.list_skills(status_filter=["active"])
        deprecated = self.store.list_skills(status_filter=["deprecated"])
        all_skills = active + deprecated

        active_path = os.path.join(out_dir, f"skillbank_active_{run_ts}.json")
        deprecated_path = os.path.join(out_dir, f"skillbank_deprecated_{run_ts}.json")
        all_path = os.path.join(out_dir, f"skillbank_all_{run_ts}.json")

        with open(active_path, "w", encoding="utf-8") as f:
            json.dump(active, f, ensure_ascii=False, indent=2)
        with open(deprecated_path, "w", encoding="utf-8") as f:
            json.dump(deprecated, f, ensure_ascii=False, indent=2)
        with open(all_path, "w", encoding="utf-8") as f:
            json.dump(all_skills, f, ensure_ascii=False, indent=2)

        return {
            "active": active_path,
            "deprecated": deprecated_path,
            "all": all_path,
        }
