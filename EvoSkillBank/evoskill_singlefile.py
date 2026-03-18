import json
import os
import re
import asyncio
import traceback
import uuid
from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer
from datetime import datetime, timezone
import numpy as np
from openai import AsyncOpenAI
from skillbank_governance import SkillBankStore, promote_to_skillbank
from prompt import (
    build_cluster_assignment_prompt,
    build_cluster_merge_prompt,
    build_distill_failure_boundary_prompt,
    build_distill_failure_observations_prompt,
    build_distill_failure_situation_prompt,
    build_distill_success_observations_prompt,
    build_distill_success_situation_prompt,
    build_distill_success_steps_prompt,
    build_skill_basic_fields_prompt,
    build_skill_safety_prompt,
    build_skill_structure_prompt,
    build_skill_when_to_use_prompt,
)

DEFAULT_EMBED_MODEL_PATH = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-mtai/users/zhoushuaiyu/Models/Qwen3-Embedding-0.6B"

# =========================
# LLM CLIENT
# =========================

class LLMClient:
    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY", "EMPTY")
        base_url = os.getenv("OPENAI_BASE_URL", "http://33.32.42.144:8000/v1")
        model = os.getenv("CHAT_MODEL", "deepseek-v32")

        if api_key and base_url:
            self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
            self.model = model
            self.max_tokens = 32768
            self.timeout_seconds = 600
        else:
            self._client = None

    async def complete(self, prompt: str) -> str:
        if not self._client:
            return ""

        try:
            response = await self._client.chat.completions.create(
                model=self.model, messages=[{"role": "user", "content": prompt}], max_tokens=32768, timeout=600.0
            )

            content = response.choices[0].message.content
            token_usage = response.usage.model_dump_json()
            res = {"response": response, "content": content, "token_usage": token_usage}
            return res
        except Exception as e:
            print(traceback.format_exc())
            return None
    
    def extract_json_response(self, response: str) -> dict:
        text = response.strip()
        if not text:
            return {}
        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            pass
        
        match = re.search(r"```json\s*([\s\S]*?)\s*```", response, re.DOTALL)
        if match:
            json_str = match.group(1).strip()
        else:
            fallback_match = re.search(r"```\s*([\s\S]*?)\s*```", response, re.DOTALL)
            if fallback_match:
                json_str = fallback_match.group(1).strip()
            else:
                json_str = response.strip()

        try:
            return json.loads(json_str)
        except Exception as e:
            print(f"[Error] JSON Extract Failed: {e}")
            return {}
        
    async def complete_json(self, prompt, required_keys):
        retry_num = 5
        while retry_num > 0:
            retry_num -= 1
            try:
                raw_response = await self.complete(prompt)
                result_json = self.extract_json_response(raw_response["content"])
                
                if result_json and all(k in result_json for k in required_keys):
                    return result_json
                # return result_json
            except Exception as e:
                print(f"request failure {e}")
                continue
        print(f"📊 Failed to extract JSON for keys: {required_keys}")
        return {}


# =========================
# EMBEDDING
# =========================

class EmbeddingClient:
    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or os.getenv("EMBED_MODEL_PATH", DEFAULT_EMBED_MODEL_PATH)
        self._model = SentenceTransformer(self.model_path)

    def embed(self, text: str):
        return self._model.encode(text, normalize_embeddings=True)

# =========================
# MAIN PIPELINE
# =========================

class SkillEvolutionRunner:
    def __init__(
        self,
        store: SkillBankStore,
        llm: LLMClient,
        embedder: EmbeddingClient,
        out_dir: str,
        run_ts: str,
    ):
        self.store = store
        self.llm = llm
        self.embedder = embedder
        self.out_dir = out_dir
        self.run_ts = run_ts

    async def distill_episode(self, ep: Dict[str, Any]) -> Dict[str, Any]:
        episode_text = json.dumps(ep, ensure_ascii=False, indent=2)

        if ep["outcome"]["success"]:
            # -------------------------
            # success pass 1: situation_signature
            # -------------------------
            prompt1 = build_distill_success_situation_prompt(episode_text)

            part1 = await self.llm.complete_json(prompt1, ["situation_signature"])
            if not part1:
                part1 = {}

            # -------------------------
            # success pass 2: supporting_observations + when_to_use_cues
            # -------------------------
            prompt2 = build_distill_success_observations_prompt(episode_text)

            part2 = await self.llm.complete_json(prompt2, ["supporting_observations", "when_to_use_cues"])
            if not part2:
                part2 = {}

            # -------------------------
            # success pass 3: key_steps
            # -------------------------
            prompt3 = build_distill_success_steps_prompt(episode_text)

            part3 = await self.llm.complete_json(prompt3, ["key_steps"])
            if not part3:
                part3 = {}

            situation_signature = part1.get("situation_signature", {})
            if not situation_signature:
                situation_signature = {
                    "query_shape": ["generic_reasoning"],
                    "requires_intermediate_facts": True if ep.get("task_family") == "multi_hop_reasoning" else None,
                    "ambiguity_present": False,
                }

            supporting_observations = part2.get("supporting_observations", []) or []
            if not supporting_observations:
                supporting_observations = ["the episode succeeded according to the outcome signal"]

            when_to_use_cues = part2.get("when_to_use_cues", []) or []
            if not when_to_use_cues:
                when_to_use_cues = ["use when the task requires intermediate evidence before answering"]

            key_steps = part3.get("key_steps", []) or []
            if not key_steps:
                key_steps = ["collect the required evidence", "answer after evidence is complete"]

            return {
                "type": "success",
                "situation_signature": {
                    "query_shape": list(dict.fromkeys(situation_signature.get("query_shape", []))),
                    "requires_intermediate_facts": situation_signature.get("requires_intermediate_facts"),
                    "ambiguity_present": situation_signature.get("ambiguity_present"),
                },
                "supporting_observations": list(dict.fromkeys([x.strip() for x in supporting_observations if isinstance(x, str) and x.strip()])),
                "when_to_use_cues": list(dict.fromkeys([x.strip() for x in when_to_use_cues if isinstance(x, str) and x.strip()])),
                "key_steps": list(dict.fromkeys([x.strip() for x in key_steps if isinstance(x, str) and x.strip()])),
            }

        else:
            # -------------------------
            # failure pass 1: situation_signature
            # -------------------------
            prompt1 = build_distill_failure_situation_prompt(episode_text)

            part1 = await self.llm.complete_json(prompt1, ["situation_signature"])
            if not part1:
                part1 = {}

            # -------------------------
            # failure pass 2: supporting_observations + failure_step + observed_failures
            # -------------------------
            prompt2 = build_distill_failure_observations_prompt(episode_text)

            part2 = await self.llm.complete_json(prompt2, ["supporting_observations", "failure_step", "observed_failures"])
            if not part2:
                part2 = {}

            # -------------------------
            # failure pass 3: missing_preconditions + when_to_use_violation
            # -------------------------
            prompt3 = build_distill_failure_boundary_prompt(episode_text)

            part3 = await self.llm.complete_json(prompt3, ["missing_preconditions", "when_to_use_violation"])
            if not part3:
                part3 = {}

            traj_text = " ".join(str(step.get("content", "")) for step in ep.get("trajectory", [])).lower()
            query_text = (ep.get("query") or "").lower()

            situation_signature = part1.get("situation_signature", {})
            if not situation_signature:
                situation_signature = {
                    "query_shape": ["generic_reasoning"],
                    "requires_intermediate_facts": True if ep.get("task_family") == "multi_hop_reasoning" else None,
                    "ambiguity_present": True if ("birthplace" in traj_text and "nationality" in query_text) else False,
                }

            supporting_observations = part2.get("supporting_observations", []) or []
            if not supporting_observations:
                supporting_observations = ep.get("outcome", {}).get("notes", []) or ["the episode failed according to the outcome signal"]

            failure_step = part2.get("failure_step", "unknown") or "unknown"

            observed_failures = part2.get("observed_failures", []) or []
            if not observed_failures:
                if "birthplace" in traj_text and "nationality" in query_text:
                    observed_failures = ["used birthplace as a proxy for nationality"]
                else:
                    observed_failures = ["the strategy failed on this episode"]

            missing_preconditions = part3.get("missing_preconditions", []) or []
            if not missing_preconditions:
                if "birthplace" in traj_text and "nationality" in query_text:
                    missing_preconditions = [
                        "the exact target attribute must be identified before retrieval",
                        "nationality should be retrieved directly instead of using birthplace as a proxy",
                    ]
                else:
                    missing_preconditions = ["required evidence should be validated before answering"]

            when_to_use_violation = part3.get("when_to_use_violation", []) or []
            if not when_to_use_violation:
                if "birthplace" in traj_text and "nationality" in query_text:
                    when_to_use_violation = [
                        "do not use this strategy when the queried attribute has not been explicitly identified"
                    ]
                else:
                    when_to_use_violation = []

            return {
                "type": "failure",
                "situation_signature": {
                    "query_shape": list(dict.fromkeys(situation_signature.get("query_shape", []))),
                    "requires_intermediate_facts": situation_signature.get("requires_intermediate_facts"),
                    "ambiguity_present": situation_signature.get("ambiguity_present"),
                },
                "supporting_observations": list(dict.fromkeys([x.strip() for x in supporting_observations if isinstance(x, str) and x.strip()])),
                "failure_step": failure_step,
                "observed_failures": list(dict.fromkeys([x.strip() for x in observed_failures if isinstance(x, str) and x.strip()])),
                "missing_preconditions": list(dict.fromkeys([x.strip() for x in missing_preconditions if isinstance(x, str) and x.strip()])),
                "when_to_use_violation": list(dict.fromkeys([x.strip() for x in when_to_use_violation if isinstance(x, str) and x.strip()])),
            }

    # =========================
    # AGGREGATE (INCREMENTAL CLUSTERING)
    # =========================

    async def aggregate(
            self,
            experiences: List[Dict[str, Any]],
        high_threshold: float = 0.82,
        low_threshold: float = 0.68,
        merge_threshold: float = 0.86,
        min_support: int = 3,
        min_avg_similarity: float = 0.72,
        min_nonempty_ratio: float = 0.65,
        min_unique_ratio: float = 0.35,
        min_avg_text_length: float = 12.0,
        representative_k: int = 3,
    ):
        import numpy as np
        import math

        # ---------------------------------------------------
        # 1) split success / failure
        # ---------------------------------------------------
        success_exps = [x for x in experiences if x.get("type") == "success"]
        failure_exps = [x for x in experiences if x.get("type") == "failure"]

        # ---------------------------------------------------
        # 2) textualization
        # ---------------------------------------------------
        def textualize(exp: Dict[str, Any]) -> str:
            sig = exp.get("situation_signature", {}) or {}
            query_shape = ", ".join(sig.get("query_shape", []) or [])
            requires_intermediate_facts = sig.get("requires_intermediate_facts")
            ambiguity_present = sig.get("ambiguity_present")

            if exp.get("type") == "success":
                when_to_use_cues = exp.get("when_to_use_cues", []) or []
                key_steps = exp.get("key_steps", []) or []
                supporting_observations = exp.get("supporting_observations", []) or []

                parts = [
                    "type: success",
                    f"query_shape: {query_shape}",
                    f"requires_intermediate_facts: {requires_intermediate_facts}",
                    f"ambiguity_present: {ambiguity_present}",
                ]
                if when_to_use_cues:
                    parts.append("when_to_use_cues:")
                    parts.extend([f"- {x}" for x in when_to_use_cues])
                if key_steps:
                    parts.append("key_steps:")
                    parts.extend([f"- {x}" for x in key_steps])
                if supporting_observations:
                    parts.append("supporting_observations:")
                    parts.extend([f"- {x}" for x in supporting_observations])
                return "\n".join(parts)

            failure_step = exp.get("failure_step", "unknown")
            observed_failures = exp.get("observed_failures", []) or []
            missing_preconditions = exp.get("missing_preconditions", []) or []
            when_to_use_violation = exp.get("when_to_use_violation", []) or []
            supporting_observations = exp.get("supporting_observations", []) or []

            parts = [
                "type: failure",
                f"query_shape: {query_shape}",
                f"requires_intermediate_facts: {requires_intermediate_facts}",
                f"ambiguity_present: {ambiguity_present}",
                f"failure_step: {failure_step}",
            ]
            if observed_failures:
                parts.append("observed_failures:")
                parts.extend([f"- {x}" for x in observed_failures])
            if missing_preconditions:
                parts.append("missing_preconditions:")
                parts.extend([f"- {x}" for x in missing_preconditions])
            if when_to_use_violation:
                parts.append("when_to_use_violation:")
                parts.extend([f"- {x}" for x in when_to_use_violation])
            if supporting_observations:
                parts.append("supporting_observations:")
                parts.extend([f"- {x}" for x in supporting_observations])
            return "\n".join(parts)

        # ---------------------------------------------------
        # 3) small utilities
        # ---------------------------------------------------
        def cosine(a: np.ndarray, b: np.ndarray) -> float:
            denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
            return float(np.dot(a, b) / denom)

        def nonempty_ratio(exp: Dict[str, Any]) -> float:
            sig = exp.get("situation_signature", {}) or {}
            fields = [
                bool(sig.get("query_shape")),
                sig.get("requires_intermediate_facts") is not None,
                sig.get("ambiguity_present") is not None,
            ]
            if exp.get("type") == "success":
                fields.extend([
                    bool(exp.get("when_to_use_cues")),
                    bool(exp.get("key_steps")),
                    bool(exp.get("supporting_observations")),
                ])
            else:
                fields.extend([
                    bool(exp.get("failure_step")),
                    bool(exp.get("observed_failures")),
                    bool(exp.get("missing_preconditions")),
                    bool(exp.get("when_to_use_violation")),
                    bool(exp.get("supporting_observations")),
                ])
            return sum(1 for x in fields if x) / max(len(fields), 1)

        def update_cluster(cluster, exp, text, vec):
            cluster["_items"].append(exp)
            cluster["_texts"].append(text)
            cluster["_vectors"].append(vec)
            cluster["_centroid"] = np.mean(cluster["_vectors"], axis=0)

        def build_new_cluster(cluster_id: str, exp, text, vec, cluster_type: str):
            return {
                "cluster_id": cluster_id,
                "type": cluster_type,
                "_items": [exp],
                "_texts": [text],
                "_vectors": [vec],
                "_centroid": vec,
            }

        def compute_cluster_metrics(cluster):
            vectors = cluster["_vectors"]
            centroid = cluster["_centroid"]
            sims = [cosine(v, centroid) for v in vectors]
            avg_sim = float(np.mean(sims)) if sims else 0.0

            nonempty_scores = [nonempty_ratio(x) for x in cluster["_items"]]
            avg_nonempty = float(np.mean(nonempty_scores)) if nonempty_scores else 0.0

            unique_ratio = len(set(cluster["_texts"])) / max(len(cluster["_texts"]), 1)

            text_lens = [len(t.split()) for t in cluster["_texts"]]
            avg_text_len = float(np.mean(text_lens)) if text_lens else 0.0

            # representatives: pick most central items
            ranked = sorted(
                list(range(len(vectors))),
                key=lambda i: cosine(vectors[i], centroid),
                reverse=True,
            )
            rep_idx = ranked[:representative_k]
            representatives = [cluster["_items"][i] for i in rep_idx]
            representative_texts = [cluster["_texts"][i] for i in rep_idx]

            mature_reasons = []
            is_mature = True

            if len(cluster["_items"]) >= min_support:
                mature_reasons.append(f"size>={min_support}")
            else:
                is_mature = False

            if avg_sim >= min_avg_similarity:
                mature_reasons.append(f"avg_similarity>={min_avg_similarity}")
            else:
                is_mature = False

            if avg_nonempty >= min_nonempty_ratio:
                mature_reasons.append(f"nonempty_ratio>={min_nonempty_ratio}")
            else:
                is_mature = False

            if unique_ratio >= min_unique_ratio:
                mature_reasons.append(f"unique_text_ratio>={min_unique_ratio}")
            else:
                is_mature = False

            if avg_text_len >= min_avg_text_length:
                mature_reasons.append(f"avg_text_length>={min_avg_text_length}")
            else:
                is_mature = False

            return {
                "cluster_id": cluster["cluster_id"],
                "type": cluster["type"],
                "items": cluster["_items"],                 # full experiences preserved
                "texts": cluster["_texts"],                 # textualization preserved
                "representatives": representatives,         # representative experiences
                "representative_texts": representative_texts,
                "size": len(cluster["_items"]),
                "avg_similarity": round(avg_sim, 4),
                "nonempty_ratio": round(avg_nonempty, 4),
                "unique_text_ratio": round(unique_ratio, 4),
                "avg_text_length": round(avg_text_len, 4),
                "is_mature": is_mature,
                "mature_reasons": mature_reasons,
            }

        # ---------------------------------------------------
        # 4) LLM judge for ambiguous assignment
        # ---------------------------------------------------
        async def llm_judge_assignment(new_text: str, candidate_clusters: List[Dict[str, Any]]) -> str:
            if not candidate_clusters:
                return "new_cluster"

            candidates_block = []
            for c in candidate_clusters:
                rep_texts = c["representative_texts"][:2]
                joined = "\n\n".join(rep_texts)
                candidates_block.append(
                    f'Cluster ID: {c["cluster_id"]}\nRepresentative texts:\n{joined}'
                )

            prompt = build_cluster_assignment_prompt(new_text, chr(10).join(candidates_block))

            response = await self.llm.complete_json(prompt, ["decision"])
            decision = (response or {}).get("decision", "new_cluster")
            return decision

        # ---------------------------------------------------
        # 5) LLM judge for cluster merge in offline refinement
        # ---------------------------------------------------
        async def llm_judge_merge(cluster_a: Dict[str, Any], cluster_b: Dict[str, Any]) -> bool:
            prompt = build_cluster_merge_prompt(
                chr(10).join(cluster_a["representative_texts"][:2]),
                chr(10).join(cluster_b["representative_texts"][:2]),
            )

            response = await self.llm.complete_json(prompt, ["decision"])
            return (response or {}).get("decision", "separate") == "merge"

        # ---------------------------------------------------
        # 6) Stage 1 - online incremental clustering
        # ---------------------------------------------------
        async def run_incremental(pool: List[Dict[str, Any]], cluster_type: str):
            clusters = []
            counter = 0

            for exp in pool:
                text = textualize(exp)
                vec = self.embedder.embed(text)

                if not clusters:
                    counter += 1
                    clusters.append(build_new_cluster(f"{cluster_type}_cluster_{counter:04d}", exp, text, vec, cluster_type))
                    continue

                scored = []
                for c in clusters:
                    sim = cosine(vec, c["_centroid"])
                    scored.append((sim, c))
                scored.sort(key=lambda x: x[0], reverse=True)

                top_sim, top_cluster = scored[0]

                # strong match -> directly assign
                if top_sim >= high_threshold:
                    update_cluster(top_cluster, exp, text, vec)
                    continue

                # weak match -> new cluster
                if top_sim < low_threshold:
                    counter += 1
                    clusters.append(build_new_cluster(f"{cluster_type}_cluster_{counter:04d}", exp, text, vec, cluster_type))
                    continue

                # ambiguous zone -> ask LLM among top-2 candidates
                candidate_working = []
                top_candidates = scored[:2]
                for sim, c in top_candidates:
                    candidate_working.append(compute_cluster_metrics(c))

                decision = await llm_judge_assignment(text, candidate_working)

                chosen = None
                for c in clusters:
                    if c["cluster_id"] == decision:
                        chosen = c
                        break

                if chosen is not None:
                    update_cluster(chosen, exp, text, vec)
                else:
                    counter += 1
                    clusters.append(build_new_cluster(f"{cluster_type}_cluster_{counter:04d}", exp, text, vec, cluster_type))

            return clusters

        # ---------------------------------------------------
        # 7) Stage 2 - offline refinement / merge
        # ---------------------------------------------------
        async def refine_clusters(clusters: List[Dict[str, Any]], cluster_type: str):
            if len(clusters) <= 1:
                return clusters

            changed = True
            rounds = 0

            while changed and rounds < 3:
                changed = False
                rounds += 1

                i = 0
                while i < len(clusters):
                    j = i + 1
                    while j < len(clusters):
                        sim = cosine(clusters[i]["_centroid"], clusters[j]["_centroid"])

                        should_merge = False

                        if sim >= merge_threshold:
                            should_merge = True
                        elif sim >= low_threshold:
                            cluster_a_preview = compute_cluster_metrics(clusters[i])
                            cluster_b_preview = compute_cluster_metrics(clusters[j])
                            should_merge = await llm_judge_merge(cluster_a_preview, cluster_b_preview)

                        if should_merge:
                            # merge j into i
                            for exp, text, vec in zip(clusters[j]["_items"], clusters[j]["_texts"], clusters[j]["_vectors"]):
                                update_cluster(clusters[i], exp, text, vec)
                            clusters.pop(j)
                            changed = True
                        else:
                            j += 1
                    i += 1

            return clusters

        # ---------------------------------------------------
        # 8) Run two-stage clustering separately for success/failure
        # ---------------------------------------------------
        success_clusters_working = await run_incremental(success_exps, "success")
        failure_clusters_working = await run_incremental(failure_exps, "failure")

        success_clusters_working = await refine_clusters(success_clusters_working, "success")
        failure_clusters_working = await refine_clusters(failure_clusters_working, "failure")

        # ---------------------------------------------------
        # 9) Finalize / compute mature clusters
        # ---------------------------------------------------
        success_clusters = [compute_cluster_metrics(c) for c in success_clusters_working]
        failure_clusters = [compute_cluster_metrics(c) for c in failure_clusters_working]

        mature_success_clusters = [c for c in success_clusters if c["is_mature"]]
        mature_failure_clusters = [c for c in failure_clusters if c["is_mature"]]

        return {
            "success_clusters": success_clusters,
            "failure_clusters": failure_clusters,
            "mature_success_clusters": mature_success_clusters,
            "mature_failure_clusters": mature_failure_clusters,
        }

    # =========================
    # SKILL GENERATION
    # =========================

    async def generate_skill(self, cluster: Dict[str, Any], task_family: str = "auto") -> Dict[str, Any]:
        cluster_type = cluster.get("type", "success")
        cluster_size = cluster.get("size", len(cluster.get("items", [])))
        representatives = cluster.get("representatives", [])[:3]
        representative_texts = cluster.get("representative_texts", [])[:3]
        items = cluster.get("items", [])[:5]

        cluster_context = {
            "cluster_id": cluster.get("cluster_id"),
            "type": cluster_type,
            "size": cluster_size,
            "avg_similarity": cluster.get("avg_similarity"),
            "mature_reasons": cluster.get("mature_reasons", []),
            "representatives": representatives,
            "representative_texts": representative_texts,
            "sample_items": items,
        }
        cluster_text = json.dumps(cluster_context, ensure_ascii=False, indent=2)

        if cluster_type == "success":
            cluster_role_hint = (
                "This cluster is mainly composed of SUCCESS experiences. "
                "Your goal is to abstract a reusable STRATEGY skill: when to use it, core principle, and typical steps."
            )
        else:
            cluster_role_hint = (
                "This cluster is mainly composed of FAILURE experiences. "
                "Your goal is to abstract a reusable SAFETY/CONSTRAINT skill: when errors happen, how to avoid them, "
                "and what guardrails/preconditions are required."
            )

        # ---------------------------------------------------
        # Pass 1: title + principle (task_family is fixed by evolution entry)
        # ---------------------------------------------------
        prompt1 = build_skill_basic_fields_prompt(cluster_role_hint, cluster_text)

        basic_fields = await self.llm.complete_json(prompt1, ["title", "principle"])
        if not basic_fields:
            basic_fields = {}

        task_family = (task_family or "").strip() or "auto"
        title = (basic_fields.get("title") or "").strip() or "Auto Generated Skill"
        principle = (basic_fields.get("principle") or "").strip()
        if not principle:
            principle = (
                "Derived from a stable successful experience cluster."
                if cluster_type == "success"
                else "Derived from a stable failure pattern cluster to prevent repeated mistakes."
            )

        # ---------------------------------------------------
        # Pass 2: when_to_use
        # ---------------------------------------------------
        prompt2 = build_skill_when_to_use_prompt(
            json.dumps({"task_family": task_family, "title": title, "principle": principle}, ensure_ascii=False, indent=2),
            cluster_text,
        )

        when_fields = await self.llm.complete_json(prompt2, ["when_to_use"])
        if not when_fields:
            when_fields = {}

        when_to_use = when_fields.get("when_to_use", {}) or {}
        when_to_use = {
            "summary": (when_to_use.get("summary") or "Use when this experience pattern strongly matches the task.").strip(),
            "positive_cues": list(dict.fromkeys([x.strip() for x in (when_to_use.get("positive_cues") or []) if isinstance(x, str) and x.strip()])),
            "negative_cues": list(dict.fromkeys([x.strip() for x in (when_to_use.get("negative_cues") or []) if isinstance(x, str) and x.strip()])),
            "required_conditions": list(dict.fromkeys([x.strip() for x in (when_to_use.get("required_conditions") or []) if isinstance(x, str) and x.strip()])),
            "forbidden_conditions": list(dict.fromkeys([x.strip() for x in (when_to_use.get("forbidden_conditions") or []) if isinstance(x, str) and x.strip()])),
            "stage": (when_to_use.get("stage") or "planning").strip(),
        }
        if when_to_use["stage"] not in {"planning", "execution", "verification"}:
            when_to_use["stage"] = "planning"

        # ---------------------------------------------------
        # Pass 3: action_skeleton + retrieval_features
        # ---------------------------------------------------
        prompt3 = build_skill_structure_prompt(
            json.dumps(
                {"task_family": task_family, "title": title, "principle": principle, "when_to_use": when_to_use},
                ensure_ascii=False,
                indent=2,
            ),
            cluster_text,
        )

        structure_fields = await self.llm.complete_json(prompt3, ["action_skeleton", "retrieval_features"])
        if not structure_fields:
            structure_fields = {}

        action_skeleton = list(dict.fromkeys([
            x.strip() for x in (structure_fields.get("action_skeleton") or [])
            if isinstance(x, str) and x.strip()
        ]))
        if not action_skeleton:
            action_skeleton = (
                [
                    "identify the task structure",
                    "collect the required evidence",
                    "answer only after evidence is sufficient",
                ]
                if cluster_type == "success"
                else [
                    "identify the failure-prone condition",
                    "check preconditions explicitly",
                    "avoid unsafe shortcuts or proxy reasoning",
                ]
            )

        retrieval_features = structure_fields.get("retrieval_features", {}) or {}
        retrieval_features = {
            "keywords": list(dict.fromkeys([x.strip() for x in (retrieval_features.get("keywords") or []) if isinstance(x, str) and x.strip()])),
            "benchmark_tags": list(dict.fromkeys([x.strip() for x in (retrieval_features.get("benchmark_tags") or []) if isinstance(x, str) and x.strip()])),
            "env_tags": list(dict.fromkeys([x.strip() for x in (retrieval_features.get("env_tags") or []) if isinstance(x, str) and x.strip()])),
        }

        # ---------------------------------------------------
        # Pass 4: known_failure_modes + guardrails
        # ---------------------------------------------------
        prompt4 = build_skill_safety_prompt(
            json.dumps(
                {
                    "task_family": task_family,
                    "title": title,
                    "principle": principle,
                    "when_to_use": when_to_use,
                    "action_skeleton": action_skeleton,
                    "retrieval_features": retrieval_features,
                },
                ensure_ascii=False,
                indent=2,
            ),
            cluster_text,
        )

        safety_fields = await self.llm.complete_json(prompt4, ["known_failure_modes", "guardrails"])
        if not safety_fields:
            safety_fields = {}

        known_failure_modes = list(dict.fromkeys([
            x.strip() for x in (safety_fields.get("known_failure_modes") or [])
            if isinstance(x, str) and x.strip()
        ]))
        guardrails = list(dict.fromkeys([
            x.strip() for x in (safety_fields.get("guardrails") or [])
            if isinstance(x, str) and x.strip()
        ]))

        if not guardrails:
            guardrails = (
                ["verify critical preconditions before executing the strategy"]
                if cluster_type == "failure"
                else ["do not execute the strategy without sufficient evidence"]
            )

        # ---------------------------------------------------
        # Program-filled fields
        # ---------------------------------------------------
        now_iso = datetime.now(timezone.utc).isoformat()

        if task_family == "search":
            prefix = "search"
        elif task_family == "alfworld":
            prefix = "alfworld"
        elif task_family == "webshop":
            prefix = "webshop"
        else:
            prefix = "auto"

        skill_id = f"{prefix}_{uuid.uuid4().hex[:6]}"

        skill = {
            "skill_id": skill_id,
            "task_family": task_family,
            "title": title,
            "principle": principle,
            "when_to_use": when_to_use,
            "action_skeleton": action_skeleton,
            "retrieval_features": retrieval_features,
            "known_failure_modes": known_failure_modes,
            "guardrails": guardrails,
            "evidence_stats": {
                "support_count": cluster_size,
                "failure_related_count": cluster_size if cluster_type == "failure" else 0,
                "validation_win_rate": 0.0,
                "last_validated_at": now_iso,
            },
            "lifecycle": {
                "status": "active",
                "version": 1,
                "superseded_by": None,
                "created_from": [cluster.get("cluster_id")] if cluster.get("cluster_id") else [],
                "updated_from": [],
            },
        }

        return skill

    @staticmethod
    def build_eval_query_subset(episodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen = set()
        eval_query_subset = []
        for ep in episodes:
            key = (ep.get("benchmark", ""), ep.get("task_family", ""), ep.get("query", ""))
            if key in seen:
                continue
            seen.add(key)
            eval_query_subset.append(
                {
                    "benchmark": ep.get("benchmark", ""),
                    "task_family": ep.get("task_family", ""),
                    "query": ep.get("query", ""),
                }
            )
        return eval_query_subset

    async def evolution(self, episodes: List[Dict[str, Any]], limit=10) -> Dict[str, Any]:
        task_family = ((episodes[0].get("task_family", "auto") if episodes else "auto") or "auto").strip()
        sem = asyncio.Semaphore(limit)
        distilled = [None] * len(episodes)
        async def sem_distill(index, ep):
            async with sem:
                exp = await self.distill_episode(ep)
                distilled[index] = exp
        tasks = [sem_distill(i, ep) for i, ep in enumerate(episodes)]
        await asyncio.gather(*tasks)

        # distilled = []
        # for ep in episodes:
        #     exp = await self.distill_episode(ep)
        #     distilled.append(exp)

        distilled_path = os.path.join(self.out_dir, f"distilled_experiences_{self.run_ts}.json")
        with open(distilled_path, "w", encoding="utf-8") as f:
            json.dump(distilled, f, ensure_ascii=False, indent=4)

        clusters = await self.aggregate(distilled)
        clusters_path = os.path.join(self.out_dir, f"clusters_{self.run_ts}.json")
        with open(clusters_path, "w", encoding="utf-8") as f:
            json.dump(clusters, f, ensure_ascii=False, indent=4)
        # mature_clusters = clusters["mature_success_clusters"] + clusters["mature_failure_clusters"]
        mature_clusters = clusters["success_clusters"] + clusters["failure_clusters"]
        
        all_generated_skills = []
        all_promotion_results = []
        promote_buffer = []

        semaphore = asyncio.Semaphore(limit) 
        async def sem_generate(cluster):
            async with semaphore:
                return await self.generate_skill(cluster, task_family=task_family)

        tasks = [sem_generate(cluster) for cluster in mature_clusters]
        for coro in asyncio.as_completed(tasks):
            skill = await coro
            
            all_generated_skills.append(skill)
            promote_buffer.append(skill)

            if len(promote_buffer) >= 10:
                promotion_result = await promote_to_skillbank(self.store, promote_buffer, self.llm)
                all_promotion_results.append({
                    "batch_index": len(all_promotion_results) + 1,
                    "batch_size": len(promote_buffer),
                    "result": promotion_result,
                })
                print(f"[LOG] Batch {len(all_promotion_results)} promoted. Size: {len(promote_buffer)}")
                promote_buffer = []

        if promote_buffer:
            print(f"[FINAL BATCH] last {len(promote_buffer)} result, save them now ...")
            promotion_result = await promote_to_skillbank(self.store, promote_buffer, self.llm)
            all_promotion_results.append({
                "batch_index": len(all_promotion_results) + 1,
                "batch_size": len(promote_buffer),
                "result": promotion_result,
            })

        generated_skills_path = os.path.join(self.out_dir, f"generated_skills_{self.run_ts}.json")
        with open(generated_skills_path, "w", encoding="utf-8") as f:
            json.dump(all_generated_skills, f, ensure_ascii=False, indent=4)

        promotion_result_path = os.path.join(self.out_dir, f"promotion_results_{self.run_ts}.json")
        with open(promotion_result_path, "w", encoding="utf-8") as f:
            json.dump(all_promotion_results, f, ensure_ascii=False, indent=4)

        return {
            "distilled": distilled,
            "clusters": clusters,
            "mature_clusters": mature_clusters,
            "all_generated_skills": all_generated_skills,
            "all_promotion_results": all_promotion_results,
            "files": {
                "distilled_experiences": distilled_path,
                "clusters": clusters_path,
                "generated_skills": generated_skills_path,
                "promotion_results": promotion_result_path,
            },
        }
