import copy
import json
import os
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None

from sentence_transformers import SentenceTransformer
from prompt import (
    build_governance_compare_prompt,
    build_governance_conflict_prompt,
    build_regression_eval_prompt,
)


EMBED_MODEL_PATH = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-mtai/users/zhoushuaiyu/Models/Qwen3-Embedding-0.6B"


@dataclass
class GovernanceDecision:
    action: str  # ADD / UPDATE / DEPRECATE / NOOP
    target_skill_id: Optional[str]
    deprecated_skill_ids: List[str]
    rationale: str
    score: float


class SkillBankStore:
    def __init__(
        self,
        sqlite_path: str = "skillbank.db",
        faiss_index_path: str = "skillbank.faiss",
        faiss_meta_path: str = "skillbank_faiss_meta.json",
        embed_model_path: str = EMBED_MODEL_PATH,
        reset_on_init: bool = False,
    ):
        self.sqlite_path = sqlite_path
        self.faiss_index_path = faiss_index_path
        self.faiss_meta_path = faiss_meta_path
        if reset_on_init:
            self._reset_storage_files()
        self.embedder = SentenceTransformer(embed_model_path)
        self.conn = sqlite3.connect(self.sqlite_path)
        self.conn.row_factory = sqlite3.Row
        self._init_db()
        self.faiss_dim = None
        self.faiss_index = None
        self.faiss_meta: List[Dict[str, Any]] = []
        self._load_or_rebuild_faiss()

    def _reset_storage_files(self):
        for path in [self.sqlite_path, self.faiss_index_path, self.faiss_meta_path]:
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError as e:
                    print(f"[SkillBankStore] failed to remove {path}: {e}")

    def _init_db(self):
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS skills (
                skill_id TEXT PRIMARY KEY,
                task_family TEXT,
                status TEXT,
                version INTEGER,
                updated_at TEXT,
                canonical_text TEXT,
                json_blob TEXT
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                log_id TEXT PRIMARY KEY,
                ts TEXT,
                action TEXT,
                skill_id TEXT,
                payload TEXT
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS eval_queries (
                query_id TEXT PRIMARY KEY,
                benchmark TEXT,
                task_family TEXT,
                query_text TEXT
            )
            """
        )
        self.conn.commit()

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _canonical_text(self, skill: Dict[str, Any]) -> str:
        when_to_use = skill.get("when_to_use", {}) or {}
        retrieval_features = skill.get("retrieval_features", {}) or {}
        parts = [
            f"task_family: {skill.get('task_family', '')}",
            f"title: {skill.get('title', '')}",
            f"principle: {skill.get('principle', '')}",
            f"when_to_use_summary: {when_to_use.get('summary', '')}",
        ]
        for key in ["positive_cues", "negative_cues", "required_conditions", "forbidden_conditions"]:
            vals = when_to_use.get(key, []) or []
            if vals:
                parts.append(f"{key}: " + " | ".join(vals))
        if skill.get("action_skeleton"):
            parts.append("action_skeleton: " + " | ".join(skill.get("action_skeleton", [])))
        if skill.get("guardrails"):
            parts.append("guardrails: " + " | ".join(skill.get("guardrails", [])))
        if skill.get("known_failure_modes"):
            parts.append("known_failure_modes: " + " | ".join(skill.get("known_failure_modes", [])))
        if retrieval_features.get("keywords"):
            parts.append("keywords: " + " | ".join(retrieval_features.get("keywords", [])))
        return "\n".join(parts)

    def _normalize_vec(self, vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        return arr / norms

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        vecs = self.embedder.encode(texts, normalize_embeddings=True)
        return self._normalize_vec(np.asarray(vecs, dtype=np.float32))

    def _load_or_rebuild_faiss(self):
        if faiss is None:
            self.faiss_index = None
            self.faiss_meta = []
            return
        if os.path.exists(self.faiss_index_path) and os.path.exists(self.faiss_meta_path):
            try:
                self.faiss_index = faiss.read_index(self.faiss_index_path)
                with open(self.faiss_meta_path, "r", encoding="utf-8") as f:
                    self.faiss_meta = json.load(f)
                self.faiss_dim = self.faiss_index.d
                return
            except Exception:
                pass
        self.rebuild_faiss()

    def rebuild_faiss(self):
        if faiss is None:
            self.faiss_index = None
            self.faiss_meta = []
            return
        skills = self.list_skills(status_filter=["active"])
        if not skills:
            self.faiss_index = None
            self.faiss_meta = []
            return
        texts = [self._canonical_text(s) for s in skills]
        vecs = self._embed_texts(texts)
        self.faiss_dim = vecs.shape[1]
        index = faiss.IndexFlatIP(self.faiss_dim)
        index.add(vecs)
        self.faiss_index = index
        self.faiss_meta = [
            {
                "skill_id": s["skill_id"],
                "task_family": s.get("task_family", ""),
                "status": s.get("lifecycle", {}).get("status", "active"),
            }
            for s in skills
        ]
        faiss.write_index(self.faiss_index, self.faiss_index_path)
        with open(self.faiss_meta_path, "w", encoding="utf-8") as f:
            json.dump(self.faiss_meta, f, ensure_ascii=False, indent=2)

    def insert_initial_skills(self, skills: List[Dict[str, Any]]):
        for s in skills:
            self.add_skill(s, rebuild=False)
        self.rebuild_faiss()

    def add_skill(self, skill: Dict[str, Any], rebuild: bool = True):
        skill = copy.deepcopy(skill)
        status = skill.get("lifecycle", {}).get("status", "active")
        version = int(skill.get("lifecycle", {}).get("version", 1))
        canonical_text = self._canonical_text(skill)
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO skills(skill_id, task_family, status, version, updated_at, canonical_text, json_blob)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                skill["skill_id"],
                skill.get("task_family", ""),
                status,
                version,
                self._now(),
                canonical_text,
                json.dumps(skill, ensure_ascii=False),
            ),
        )
        self.conn.commit()
        self._log("ADD", skill["skill_id"], skill)
        if rebuild:
            self.rebuild_faiss()

    def update_skill(self, skill_id: str, updated_skill: Dict[str, Any], rebuild: bool = True):
        updated_skill = copy.deepcopy(updated_skill)
        lifecycle = updated_skill.setdefault("lifecycle", {})
        lifecycle["status"] = lifecycle.get("status", "active")
        lifecycle["version"] = int(lifecycle.get("version", 1))
        canonical_text = self._canonical_text(updated_skill)
        cur = self.conn.cursor()
        cur.execute(
            """
            UPDATE skills SET task_family=?, status=?, version=?, updated_at=?, canonical_text=?, json_blob=?
            WHERE skill_id=?
            """,
            (
                updated_skill.get("task_family", ""),
                lifecycle["status"],
                lifecycle["version"],
                self._now(),
                canonical_text,
                json.dumps(updated_skill, ensure_ascii=False),
                skill_id,
            ),
        )
        self.conn.commit()
        self._log("UPDATE", skill_id, updated_skill)
        if rebuild:
            self.rebuild_faiss()

    def deprecate_skill(self, skill_id: str, superseded_by: Optional[str] = None, rebuild: bool = True):
        skill = self.get_skill(skill_id)
        if not skill:
            return
        skill.setdefault("lifecycle", {})["status"] = "deprecated"
        skill["lifecycle"]["superseded_by"] = superseded_by
        skill["lifecycle"]["version"] = int(skill["lifecycle"].get("version", 1)) + 1
        self.update_skill(skill_id, skill, rebuild=rebuild)
        self._log("DEPRECATE", skill_id, {"superseded_by": superseded_by})

    def _log(self, action: str, skill_id: str, payload: Any):
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO audit_log(log_id, ts, action, skill_id, payload) VALUES (?, ?, ?, ?, ?)",
            (str(uuid.uuid4()), self._now(), action, skill_id, json.dumps(payload, ensure_ascii=False)),
        )
        self.conn.commit()

    def get_skill(self, skill_id: str) -> Optional[Dict[str, Any]]:
        cur = self.conn.cursor()
        row = cur.execute("SELECT json_blob FROM skills WHERE skill_id=?", (skill_id,)).fetchone()
        if not row:
            return None
        return json.loads(row[0])

    def list_skills(self, status_filter: Optional[List[str]] = None, task_family: Optional[str] = None) -> List[Dict[str, Any]]:
        query = "SELECT json_blob FROM skills WHERE 1=1"
        params: List[Any] = []
        if status_filter:
            query += f" AND status IN ({','.join(['?'] * len(status_filter))})"
            params.extend(status_filter)
        if task_family:
            query += " AND task_family=?"
            params.append(task_family)
        rows = self.conn.cursor().execute(query, params).fetchall()
        return [json.loads(r[0]) for r in rows]

    # def set_eval_queries(self, queries: List[Dict[str, Any]]):
    #     cur = self.conn.cursor()
    #     cur.execute("DELETE FROM eval_queries")
    #     for q in queries:
    #         cur.execute(
    #             "INSERT INTO eval_queries(query_id, benchmark, task_family, query_text) VALUES (?, ?, ?, ?)",
    #             (str(uuid.uuid4()), q.get("benchmark", ""), q.get("task_family", ""), q["query"]),
    #         )
    #     self.conn.commit()

    def get_eval_queries(self, task_family: Optional[str] = None, limit: int = 8) -> List[Dict[str, Any]]:
        cur = self.conn.cursor()
        if task_family:
            rows = cur.execute(
                "SELECT benchmark, task_family, query_text FROM eval_queries WHERE task_family=? LIMIT ?",
                (task_family, limit),
            ).fetchall()
        else:
            rows = cur.execute(
                "SELECT benchmark, task_family, query_text FROM eval_queries LIMIT ?",
                (limit,),
            ).fetchall()
        return [{"benchmark": r[0], "task_family": r[1], "query": r[2]} for r in rows]

    def retrieve(self, query: str, task_family: Optional[str] = None, top_k: int = 5) -> List[Dict[str, Any]]:
        active_skills = self.list_skills(status_filter=["active"], task_family=task_family)
        if not active_skills:
            return []

        qvec = self._embed_texts([query])[0]

        if self.faiss_index is None or faiss is None or len(self.faiss_meta) != len(self.list_skills(status_filter=["active"])):
            # fallback dense scan
            scored = []
            for s in active_skills:
                svec = self._embed_texts([self._canonical_text(s)])[0]
                sim = float(np.dot(qvec, svec))
                scored.append((sim, s))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [s for _, s in scored[:top_k]]

        D, I = self.faiss_index.search(qvec[None, :], min(max(top_k * 6, 20), len(self.faiss_meta)))
        out = []
        for idx in I[0].tolist():
            if idx < 0 or idx >= len(self.faiss_meta):
                continue
            meta = self.faiss_meta[idx]
            if task_family and meta.get("task_family") != task_family:
                continue
            skill = self.get_skill(meta["skill_id"])
            if skill and skill.get("lifecycle", {}).get("status", "active") == "active":
                out.append(skill)
            if len(out) >= top_k:
                break
        return out


def _dedup(xs: List[str]) -> List[str]:
    out = []
    seen = set()
    for x in xs:
        if not isinstance(x, str):
            continue
        x = x.strip()
        if not x or x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def _normalize_skill(candidate: Dict[str, Any]) -> Dict[str, Any]:
    skill = copy.deepcopy(candidate)
    skill["title"] = (skill.get("title") or "").strip()
    skill["principle"] = (skill.get("principle") or "").strip()
    skill.setdefault("when_to_use", {})
    for key in ["positive_cues", "negative_cues", "required_conditions", "forbidden_conditions"]:
        skill["when_to_use"][key] = _dedup(skill["when_to_use"].get(key, []) or [])
    skill["when_to_use"]["summary"] = (skill["when_to_use"].get("summary") or "").strip()
    stage = (skill["when_to_use"].get("stage") or "planning").strip()
    skill["when_to_use"]["stage"] = stage if stage in {"planning", "execution", "verification"} else "planning"
    skill["action_skeleton"] = _dedup(skill.get("action_skeleton", []) or [])
    skill["guardrails"] = _dedup(skill.get("guardrails", []) or [])
    skill["known_failure_modes"] = _dedup(skill.get("known_failure_modes", []) or [])
    skill.setdefault("retrieval_features", {})
    for key in ["keywords", "benchmark_tags", "env_tags"]:
        skill["retrieval_features"][key] = _dedup(skill["retrieval_features"].get(key, []) or [])
    skill.setdefault("evidence_stats", {})
    skill.setdefault("lifecycle", {})
    return skill


def _merge_skill(existing: Dict[str, Any], candidate: Dict[str, Any], source_cluster_id: Optional[str] = None) -> Dict[str, Any]:
    merged = copy.deepcopy(existing)
    merged.setdefault("lifecycle", {})
    merged.setdefault("when_to_use", {})
    merged.setdefault("retrieval_features", {})
    merged.setdefault("evidence_stats", {})

    # conservative unions for boundary and safety
    for key in ["positive_cues", "negative_cues", "required_conditions", "forbidden_conditions"]:
        merged["when_to_use"][key] = _dedup((merged["when_to_use"].get(key, []) or []) + (candidate.get("when_to_use", {}).get(key, []) or []))
    for key in ["keywords", "benchmark_tags", "env_tags"]:
        merged["retrieval_features"][key] = _dedup((merged["retrieval_features"].get(key, []) or []) + (candidate.get("retrieval_features", {}).get(key, []) or []))

    merged["action_skeleton"] = _dedup((merged.get("action_skeleton", []) or []) + (candidate.get("action_skeleton", []) or []))
    merged["guardrails"] = _dedup((merged.get("guardrails", []) or []) + (candidate.get("guardrails", []) or []))
    merged["known_failure_modes"] = _dedup((merged.get("known_failure_modes", []) or []) + (candidate.get("known_failure_modes", []) or []))

    # prefer richer summary/principle from candidate if clearly longer and non-empty
    if len(candidate.get("principle", "")) > len(merged.get("principle", "")) + 20:
        merged["principle"] = candidate["principle"]
    if len(candidate.get("title", "")) > 0 and len(merged.get("title", "")) == 0:
        merged["title"] = candidate["title"]
    if len(candidate.get("when_to_use", {}).get("summary", "")) > len(merged.get("when_to_use", {}).get("summary", "")) + 15:
        merged["when_to_use"]["summary"] = candidate["when_to_use"]["summary"]

    # keep stable task_family, stage default to existing unless missing
    if not merged.get("task_family") and candidate.get("task_family"):
        merged["task_family"] = candidate["task_family"]
    if not merged["when_to_use"].get("stage") and candidate.get("when_to_use", {}).get("stage"):
        merged["when_to_use"]["stage"] = candidate["when_to_use"]["stage"]

    # evidence and lifecycle
    existing_support = int(merged["evidence_stats"].get("support_count", 0) or 0)
    candidate_support = int(candidate.get("evidence_stats", {}).get("support_count", 0) or 0)
    existing_fail = int(merged["evidence_stats"].get("failure_related_count", 0) or 0)
    candidate_fail = int(candidate.get("evidence_stats", {}).get("failure_related_count", 0) or 0)
    merged["evidence_stats"]["support_count"] = existing_support + max(candidate_support, 1)
    merged["evidence_stats"]["failure_related_count"] = existing_fail + candidate_fail
    merged["evidence_stats"]["validation_win_rate"] = float(merged["evidence_stats"].get("validation_win_rate", 0.0) or 0.0)
    merged["evidence_stats"]["last_validated_at"] = datetime.now(timezone.utc).isoformat()
    merged["lifecycle"]["status"] = "active"
    merged["lifecycle"]["version"] = int(merged["lifecycle"].get("version", 1)) + 1
    merged["lifecycle"]["updated_from"] = _dedup((merged["lifecycle"].get("updated_from", []) or []) + ([source_cluster_id] if source_cluster_id else []))
    merged["lifecycle"].setdefault("created_from", existing.get("lifecycle", {}).get("created_from", []) or [])
    merged["lifecycle"].setdefault("superseded_by", None)
    return merged


async def _llm_compare_skill(candidate: Dict[str, Any], neighbor: Dict[str, Any], llm: Any) -> GovernanceDecision:
    prompt = build_governance_compare_prompt(
        json.dumps(candidate, ensure_ascii=False, indent=2),
        json.dumps(neighbor, ensure_ascii=False, indent=2),
    )
    out = await llm.complete_json(prompt, ["action", "target_skill_id", "deprecated_skill_ids", "rationale", "score"])
    if not out:
        return GovernanceDecision("NOOP", None, [], "Empty LLM comparison output", 0.0)
    return GovernanceDecision(
        action=(out.get("action") or "NOOP").strip().upper(),
        target_skill_id=out.get("target_skill_id"),
        deprecated_skill_ids=out.get("deprecated_skill_ids") or [],
        rationale=(out.get("rationale") or "").strip(),
        score=float(out.get("score", 0.0) or 0.0),
    )


def _heuristic_conflict(skill_a: Dict[str, Any], skill_b: Dict[str, Any]) -> bool:
    text_a = json.dumps({
        "principle": skill_a.get("principle", ""),
        "negative": skill_a.get("when_to_use", {}).get("negative_cues", []),
        "guardrails": skill_a.get("guardrails", []),
    }, ensure_ascii=False).lower()
    text_b = json.dumps({
        "principle": skill_b.get("principle", ""),
        "negative": skill_b.get("when_to_use", {}).get("negative_cues", []),
        "guardrails": skill_b.get("guardrails", []),
    }, ensure_ascii=False).lower()
    patterns = [
        ("never substitute birthplace", "birthplace as a proxy"),
        ("do not compare before", "compare before"),
        ("attribute type is still ambiguous", "use proxy attribute"),
    ]
    for a, b in patterns:
        if (a in text_a and b in text_b) or (a in text_b and b in text_a):
            return True
    return False


async def _llm_conflict(skill_a: Dict[str, Any], skill_b: Dict[str, Any], llm: Any) -> bool:
    prompt = build_governance_conflict_prompt(
        json.dumps(skill_a, ensure_ascii=False, indent=2),
        json.dumps(skill_b, ensure_ascii=False, indent=2),
    )
    out = await llm.complete_json(prompt, ["conflict"])
    return bool((out or {}).get("conflict", False))


async def _retrieval_correctness_and_fitness(
    store: SkillBankStore,
    before_skills: List[Dict[str, Any]],
    after_skills: List[Dict[str, Any]],
    query: str,
    llm: Any,
) -> Dict[str, Any]:
    prompt = build_regression_eval_prompt(
        query,
        json.dumps(before_skills, ensure_ascii=False, indent=2),
        json.dumps(after_skills, ensure_ascii=False, indent=2),
    )
    out = await llm.complete_json(prompt, ["retrieval_better", "application_better", "reason"])
    if not out:
        return {"retrieval_better": "tie", "application_better": "tie", "reason": "empty regression output"}
    return {
        "retrieval_better": (out.get("retrieval_better") or "tie").strip(),
        "application_better": (out.get("application_better") or "tie").strip(),
        "reason": (out.get("reason") or "").strip(),
    }


async def _conflict_reduction_metric(
    before_skills: List[Dict[str, Any]],
    after_skills: List[Dict[str, Any]],
    llm: Any,
) -> Dict[str, Any]:
    def count_conflicts(skills: List[Dict[str, Any]]) -> int:
        total = 0
        for i in range(len(skills)):
            for j in range(i + 1, len(skills)):
                if _heuristic_conflict(skills[i], skills[j]):
                    total += 1
        return total

    before_count = count_conflicts(before_skills)
    after_count = count_conflicts(after_skills)

    # only ask LLM if heuristic sees suspicious pairs on either side
    if before_count == 0 and after_count == 0:
        return {"before_conflicts": 0, "after_conflicts": 0, "reduced": True}

    # refine with llm on the top conflicting pair if any
    refined_before = before_count
    refined_after = after_count
    for skills, side in [(before_skills, "before"), (after_skills, "after")]:
        count = 0
        for i in range(len(skills)):
            for j in range(i + 1, len(skills)):
                if _heuristic_conflict(skills[i], skills[j]):
                    if await _llm_conflict(skills[i], skills[j], llm):
                        count += 1
        if side == "before":
            refined_before = count
        else:
            refined_after = count

    return {
        "before_conflicts": refined_before,
        "after_conflicts": refined_after,
        "reduced": refined_after <= refined_before,
    }


def _simulate_after_state(
    all_active_skills: List[Dict[str, Any]],
    candidate: Dict[str, Any],
    decision: GovernanceDecision,
    merge_target: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    skills = copy.deepcopy(all_active_skills)
    if decision.action == "ADD":
        skills.append(candidate)
        return skills

    if decision.action == "UPDATE" and merge_target is not None:
        out = []
        for s in skills:
            if s["skill_id"] == merge_target["skill_id"]:
                out.append(_merge_skill(s, candidate, source_cluster_id=(candidate.get("lifecycle", {}) or {}).get("created_from", [None])[0]))
            else:
                out.append(s)
        return out

    if decision.action == "DEPRECATE":
        deprecated_set = set(decision.deprecated_skill_ids)
        out = [s for s in skills if s["skill_id"] not in deprecated_set]
        out.append(candidate)
        return out

    return skills


def _retrieve_from_skill_list(store: SkillBankStore, query: str, skills: List[Dict[str, Any]], task_family: str, top_k: int = 5) -> List[Dict[str, Any]]:
    if not skills:
        return []
    filtered = [s for s in skills if s.get("task_family") == task_family and s.get("lifecycle", {}).get("status", "active") == "active"]
    if not filtered:
        return []
    qvec = store._embed_texts([query])[0]
    scored = []
    for s in filtered:
        svec = store._embed_texts([store._canonical_text(s)])[0]
        scored.append((float(np.dot(qvec, svec)), s))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [s for _, s in scored[:top_k]]


async def _run_regression_suite(
    store: SkillBankStore,
    candidate: Dict[str, Any],
    decision: GovernanceDecision,
    llm: Any,
    merge_target: Optional[Dict[str, Any]] = None,
    max_queries: int = 6,
) -> Dict[str, Any]:
    task_family = candidate.get("task_family", "")
    eval_queries = store.get_eval_queries(task_family=task_family, limit=max_queries)
    if not eval_queries:
        return {
            "passed": True,
            "retrieval_after_wins": 0,
            "retrieval_before_wins": 0,
            "application_after_wins": 0,
            "application_before_wins": 0,
            "conflict_reduced_count": 0,
            "conflict_worse_count": 0,
            "details": [],
            "reason": "no eval queries available; regression skipped",
        }

    active_before = store.list_skills(status_filter=["active"])
    active_after = _simulate_after_state(active_before, candidate, decision, merge_target=merge_target)

    retrieval_after_wins = 0
    retrieval_before_wins = 0
    application_after_wins = 0
    application_before_wins = 0
    conflict_reduced_count = 0
    conflict_worse_count = 0
    details = []

    for q in eval_queries:
        query_text = q["query"]
        before_retrieved = _retrieve_from_skill_list(store, query_text, active_before, task_family=task_family, top_k=5)
        after_retrieved = _retrieve_from_skill_list(store, query_text, active_after, task_family=task_family, top_k=5)

        correctness_fitness = await _retrieval_correctness_and_fitness(store, before_retrieved, after_retrieved, query_text, llm)
        conflict_metric = await _conflict_reduction_metric(before_retrieved, after_retrieved, llm)

        if correctness_fitness["retrieval_better"] == "after":
            retrieval_after_wins += 1
        elif correctness_fitness["retrieval_better"] == "before":
            retrieval_before_wins += 1

        if correctness_fitness["application_better"] == "after":
            application_after_wins += 1
        elif correctness_fitness["application_better"] == "before":
            application_before_wins += 1

        if conflict_metric["reduced"]:
            conflict_reduced_count += 1
        else:
            conflict_worse_count += 1

        details.append(
            {
                "query": query_text,
                "correctness_fitness": correctness_fitness,
                "conflict_metric": conflict_metric,
            }
        )

    passed = True
    if retrieval_after_wins < retrieval_before_wins:
        passed = False
    if application_after_wins < application_before_wins:
        passed = False
    if conflict_worse_count > conflict_reduced_count:
        passed = False

    return {
        "passed": passed,
        "retrieval_after_wins": retrieval_after_wins,
        "retrieval_before_wins": retrieval_before_wins,
        "application_after_wins": application_after_wins,
        "application_before_wins": application_before_wins,
        "conflict_reduced_count": conflict_reduced_count,
        "conflict_worse_count": conflict_worse_count,
        "details": details,
        "reason": "query-subset retrieval regression test",
    }


async def promote_to_skillbank(skillbank: SkillBankStore, generated_skills: List[Dict[str, Any]], llm: Any) -> Dict[str, Any]:
    promotion_log = []

    for raw_candidate in generated_skills:
        candidate = _normalize_skill(raw_candidate)
        candidate_family = candidate.get("task_family", "")
        neighbors = skillbank.retrieve(
            query=skillbank._canonical_text(candidate),
            task_family=candidate_family,
            top_k=5,
        )

        # default tentative decision
        if not neighbors:
            tentative = GovernanceDecision(
                action="ADD",
                target_skill_id=None,
                deprecated_skill_ids=[],
                rationale="No close neighbors in the same task family.",
                score=0.8,
            )
            merge_target = None
        else:
            best_neighbor = neighbors[0]
            tentative = await _llm_compare_skill(candidate, best_neighbor, llm)
            merge_target = best_neighbor if tentative.action == "UPDATE" and tentative.target_skill_id == best_neighbor["skill_id"] else None

            # fallback if llm gives weak/noisy decision
            if tentative.action not in {"ADD", "UPDATE", "DEPRECATE", "NOOP"}:
                tentative = GovernanceDecision("NOOP", None, [], "Invalid governance action from LLM", 0.0)
            if tentative.action == "UPDATE" and not tentative.target_skill_id:
                tentative = GovernanceDecision("NOOP", None, [], "UPDATE chosen without target_skill_id", 0.0)
            if tentative.action == "DEPRECATE" and not tentative.deprecated_skill_ids:
                # if candidate strongly conflicts with best neighbor, deprecate that neighbor
                if _heuristic_conflict(candidate, best_neighbor) or await _llm_conflict(candidate, best_neighbor, llm):
                    tentative.deprecated_skill_ids = [best_neighbor["skill_id"]]
                else:
                    tentative = GovernanceDecision("NOOP", None, [], "DEPRECATE chosen without a valid deprecated target", tentative.score)

        regression_suite = False
        if regression_suite:
            regression = await _run_regression_suite(skillbank, candidate, tentative, llm, merge_target=merge_target)
            final_action = tentative.action if regression["passed"] else "NOOP"
        else:
            final_action = tentative.action

        if final_action == "ADD":
            skillbank.add_skill(candidate, rebuild=True)
        elif final_action == "UPDATE":
            target = skillbank.get_skill(tentative.target_skill_id) if tentative.target_skill_id else None
            if target is not None:
                merged = _merge_skill(target, candidate, source_cluster_id=(candidate.get("lifecycle", {}) or {}).get("created_from", [None])[0])
                skillbank.update_skill(target["skill_id"], merged, rebuild=True)
            else:
                final_action = "NOOP"
        elif final_action == "DEPRECATE":
            skillbank.add_skill(candidate, rebuild=False)
            for skill_id in tentative.deprecated_skill_ids:
                skillbank.deprecate_skill(skill_id, superseded_by=candidate["skill_id"], rebuild=False)
            skillbank.rebuild_faiss()
        elif final_action == "NOOP":
            pass

        promotion_log.append(
            {
                "candidate_skill_id": candidate.get("skill_id"),
                "task_family": candidate_family,
                "neighbors": [n.get("skill_id") for n in neighbors],
                "tentative_action": tentative.action,
                "final_action": final_action,
                "target_skill_id": tentative.target_skill_id,
                "deprecated_skill_ids": tentative.deprecated_skill_ids,
                "rationale": tentative.rationale,
                "score": tentative.score,
                "regression": regression,
            }
        )

    return {
        "updated_skillbank_size": len(skillbank.list_skills()),
        "promotion_log": promotion_log,
    }
