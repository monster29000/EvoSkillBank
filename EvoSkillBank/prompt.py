"""Centralized prompt builders for EvoSkill pipelines."""


def build_distill_success_situation_prompt(episode_text: str) -> str:
    return f"""
You are distilling one successful episode into reusable EvoSkill experience.

Your task in this pass is only to identify the situation signature of the episode.

You should infer:
- query_shape: short reusable labels describing the task shape
- requires_intermediate_facts: whether the task requires collecting intermediate facts before answering
- ambiguity_present: whether the episode contains attribute ambiguity, entity ambiguity, or concept ambiguity

Do not retell the episode.
Do not describe success or failure.
Only output the situation signature.

Output example:
{{
  "situation_signature": {{
    "query_shape": ["comparison", "multi_hop"],
    "requires_intermediate_facts": true,
    "ambiguity_present": false
  }}
}}

Use the following episode:
{episode_text}
""".strip()


def build_distill_success_observations_prompt(episode_text: str) -> str:
    return f"""
You are distilling one successful episode into reusable EvoSkill experience.

Your task in this pass is to extract:
1. supporting_observations
2. when_to_use_cues

Meaning of supporting_observations:
- short evidence-grounded observations taken from the trajectory, outcome, or judge result
- these should explain why the strategy worked in this episode
- do not write abstract slogans

Meaning of when_to_use_cues:
- short reusable cues that tell the system when this kind of experience should be retrieved again
- these should describe task conditions, not episode-specific names or strings
- make them general enough for reuse, but not vague

Output example:
{{
  "supporting_observations": [
    "the agent collected the needed facts before answering",
    "the final answer was based on explicitly retrieved evidence"
  ],
  "when_to_use_cues": [
    "use when the task requires comparing two separately retrieved values",
    "use when the answer depends on intermediate fact collection"
  ]
}}

Use the following episode:
{episode_text}
""".strip()


def build_distill_success_steps_prompt(episode_text: str) -> str:
    return f"""
You are distilling one successful episode into reusable EvoSkill experience.

Your task in this pass is to extract the key reusable strategy steps.

These steps should be:
- high-level
- reusable in future similar tasks
- not a literal replay of the full trajectory
- not specific to the current entity names

Focus only on the steps that were important to success.

Output example:
{{
  "key_steps": [
    "identify the target entities and attributes",
    "retrieve the necessary facts separately",
    "compose the answer only after evidence is complete"
  ]
}}

Use the following episode:
{episode_text}
""".strip()


def build_distill_failure_situation_prompt(episode_text: str) -> str:
    return f"""
You are distilling one failed episode into reusable EvoSkill experience.

Your task in this pass is only to identify the situation signature of the episode.

You should infer:
- query_shape: short reusable labels describing the task shape
- requires_intermediate_facts: whether the task requires collecting intermediate facts before answering
- ambiguity_present: whether the episode contains attribute ambiguity, entity ambiguity, or concept ambiguity

Do not explain the failure yet.
Only output the situation signature.

Output example:
{{
  "situation_signature": {{
    "query_shape": ["comparison", "multi_hop"],
    "requires_intermediate_facts": true,
    "ambiguity_present": true
  }}
}}

Use the following episode:
{episode_text}
""".strip()


def build_distill_failure_observations_prompt(episode_text: str) -> str:
    return f"""
You are distilling one failed episode into reusable EvoSkill experience.

Your task in this pass is to identify:
1. supporting_observations
2. failure_step
3. observed_failures

Meaning of supporting_observations:
- short direct observations grounded in the trajectory, outcome, or judge artifacts
- these are pieces of evidence, not explanations

Meaning of failure_step:
- the single most responsible stage where the failure occurred
- choose a short label such as:
  planning, retrieval, evidence_collection, execution, verification, answer_synthesis, unknown

Meaning of observed_failures:
- concrete failure behaviors shown in this episode
- for example: collected the wrong attribute, compared too early, used a proxy attribute, skipped verification

Output example:
{{
  "supporting_observations": [
    "the trajectory searched for birthplace instead of nationality",
    "the judge artifact states that birthplace was used as a proxy"
  ],
  "failure_step": "evidence_collection",
  "observed_failures": [
    "collected the wrong attribute type",
    "used birthplace as a proxy for nationality"
  ]
}}

Use the following episode:
{episode_text}
""".strip()


def build_distill_failure_boundary_prompt(episode_text: str) -> str:
    return f"""
You are distilling one failed episode into reusable EvoSkill experience.

Your task in this pass is to identify:
1. missing_preconditions
2. when_to_use_violation

Meaning of missing_preconditions:
- what should have been true before this strategy could be safely or correctly applied
- examples: the exact target attribute must be identified first, both facts must be collected first, disambiguation must happen first

Meaning of when_to_use_violation:
- how this episode reveals that the strategy was applied outside its safe boundary
- this should describe when the strategy should not be used or should be constrained more tightly

Output example:
{{
  "missing_preconditions": [
    "the exact target attribute must be identified before retrieval",
    "the compared values must correspond to the queried attribute"
  ],
  "when_to_use_violation": [
    "do not use this strategy when the attribute type is still ambiguous",
    "do not compare proxy attributes as if they were the requested attribute"
  ]
}}

Use the following episode:
{episode_text}
""".strip()


def build_cluster_assignment_prompt(new_text: str, candidates_block: str) -> str:
    return f"""
You are deciding cluster assignment for one new experience.

A new experience is given below.
There are also several candidate clusters, each represented by a few representative texts.

Your task:
- If the new experience clearly belongs to one existing cluster, return that cluster_id.
- Otherwise return "new_cluster".

Return one JSON object only.

Example:
{{
  "decision": "success_cluster_0003"
}}

or

{{
  "decision": "new_cluster"
}}

New experience:
{new_text}

Candidate clusters:
{candidates_block}
""".strip()


def build_cluster_merge_prompt(cluster_a_text: str, cluster_b_text: str) -> str:
    return f"""
You are deciding whether two experience clusters should be merged.

You are given two clusters represented by their representative texts.

Merge them only if they clearly describe the same reusable experience pattern.
Keep them separate if they differ in task condition, strategy, failure mode, or boundary.

Return one JSON object only.

Example:
{{"decision": "merge"}}
or
{{"decision": "separate"}}

Cluster A:
{cluster_a_text}

Cluster B:
{cluster_b_text}
""".strip()


def build_skill_basic_fields_prompt(cluster_role_hint: str, cluster_text: str) -> str:
    return f"""
You are generating a final SkillBank item from one experience cluster.

{cluster_role_hint}

In this pass, output ONLY these 3 fields:
- task_family
- title
- principle

Field requirements:
1) task_family:
- Must be a stable task family name
- Prefer one of: multi_hop_reasoning / embodied_planning / shopping_search
- If not confident, use a conservative generic name (do NOT invent a long custom name)

2) title:
- Short, reusable skill name (not a long sentence)
- No episode-specific entity names, website names, or raw strings

3) principle:
- 1-2 sentences describing the core principle
- For success clusters: summarize the winning strategy
- For failure clusters: summarize the prevention principle (how to avoid recurring mistakes)

Return ONE JSON object only, exactly in this shape:
{{
  "task_family": "multi_hop_reasoning",
  "title": "Collect Exact Attributes Before Comparison",
  "principle": "Retrieve the exact target attribute explicitly before comparing, and avoid proxy attributes unless equivalence is stated."
}}

Cluster data:
{cluster_text}
""".strip()


def build_skill_when_to_use_prompt(current_skill_json: str, cluster_text: str) -> str:
    return f"""
You are generating the `when_to_use` field for a SkillBank item, using the same cluster.

Output ONLY:
- when_to_use.summary
- when_to_use.positive_cues
- when_to_use.negative_cues
- when_to_use.required_conditions
- when_to_use.forbidden_conditions
- when_to_use.stage

Field requirements:
1) summary:
- One sentence describing when this skill should be used.

2) positive_cues:
- Concrete triggers / signals (task shape, conditions)
- Generalizable, not episode-specific

3) negative_cues:
- When this skill should NOT be used (boundaries)
- Avoid vague statements

4) required_conditions:
- Preconditions that must hold before applying the skill

5) forbidden_conditions:
- Explicit situations where the skill must not be used (can be empty)

6) stage:
- Must be one of: planning / execution / verification

Return ONE JSON object only, exactly in this shape:
{{
  "when_to_use": {{
    "summary": "Use when ...",
    "positive_cues": ["..."],
    "negative_cues": ["..."],
    "required_conditions": ["..."],
    "forbidden_conditions": ["..."],
    "stage": "planning"
  }}
}}

Current skill fields:
{current_skill_json}

Cluster data:
{cluster_text}
""".strip()


def build_skill_structure_prompt(current_skill_json: str, cluster_text: str) -> str:
    return f"""
You are generating execution and retrieval fields for a SkillBank item, using the same cluster.

Output ONLY:
- action_skeleton
- retrieval_features

Field requirements:
1) action_skeleton:
- 2 to 6 high-level reusable steps
- Not a literal replay of any single episode

2) retrieval_features:
- keywords: short keywords for retrieval
- benchmark_tags: include only if confidently inferable, otherwise []
- env_tags: include only if confidently inferable, otherwise []

Return ONE JSON object only, exactly in this shape:
{{
  "action_skeleton": [
    "identify the target entities and attributes",
    "retrieve the required facts separately",
    "compose the answer only after evidence is complete"
  ],
  "retrieval_features": {{
    "keywords": ["compare", "exact attribute", "evidence"],
    "benchmark_tags": ["hotpotqa"],
    "env_tags": ["search_agent"]
  }}
}}

Current skill fields:
{current_skill_json}

Cluster data:
{cluster_text}
""".strip()


def build_skill_safety_prompt(current_skill_json: str, cluster_text: str) -> str:
    return f"""
You are generating safety boundary fields for a SkillBank item, using the same cluster.

Output ONLY:
- known_failure_modes
- guardrails

Field requirements:
1) known_failure_modes:
- Common ways this skill is misused or fails
- For failure clusters: summarize recurring failure patterns
- Keep them short and actionable

2) guardrails:
- Concrete constraints/checks that must be followed when executing this skill
- Must be operational, not vague

Return ONE JSON object only, exactly in this shape:
{{
  "known_failure_modes": [
    "uses a proxy attribute instead of the queried attribute",
    "compares before collecting both values"
  ],
  "guardrails": [
    "never compare before both target values are collected",
    "never substitute a proxy attribute for the queried attribute unless equivalence is explicitly stated"
  ]
}}

Current skill fields:
{current_skill_json}

Cluster data:
{cluster_text}
""".strip()


def build_governance_compare_prompt(candidate_json: str, neighbor_json: str) -> str:
    return f"""
You are performing a SkillBank governance comparison.

You have a newly generated skill candidate and an existing skill neighbor. Your task is to determine:
- Are they essentially the same and should be updated/merged?
- Is the candidate a separate skill that should be added (ADD)?
- Is the candidate significantly better and should replace the old skill (DEPRECATE, meaning the old skill should be superseded)?
- Or does the candidate lack sufficient novelty/evidence and should not be added to the library (NOOP)?

Please consider the following:
1. Do their principles highly overlap?
2. Are the `when_to_use` and `when_to_use` operations within the same application boundary?
3. Are the `action_skeleton` operations using the same strategy?
4. Are guardrails and known_failure_modes complementary or conflicting?
5. Is the candidate clearer, safer, and more complete?

It returns only a single JSON object, in the following format:
{{
  "action": "ADD",
  "target_skill_id": null,
  "deprecated_skill_ids": [],
  "rationale": "...",
  "score": 0.78
}}

Where:
- The action can only be ADD / UPDATE / DEPRECATE / NOOP
- If the action is UPDATE, then target_skill_id must be the ID of an existing skill.
- If the action is DEPRECATE, then deprecated_skill_ids should be filled with the ID of an old skill that should be deprecated; target_skill_id can be empty.
- The score is a confidence level between 0 and 1.

candidate:
{candidate_json}

neighbor:
{neighbor_json}
""".strip()


def build_governance_conflict_prompt(skill_a_json: str, skill_b_json: str) -> str:
    return f"""
You are performing conflict detection in SkillBank.

Determine if the following two skills have a "substantial conflict".

A substantial conflict is defined as:
- Opposite principles
- Explicitly contradictory when_to_use boundaries
- Conflicting guardrails
- One encouraged practice is explicitly prohibited by the other

Return only a single JSON object:
{{"conflict": true}}
or
{{"conflict": false}}

skill_a:
{skill_a_json}

skill_b:
{skill_b_json}
""".strip()


def build_regression_eval_prompt(query: str, before_json: str, after_json: str) -> str:
    return f"""
You are performing a lightweight regression test on SkillBank.

Given a benchmark query and the skills retrieved before and after an update, determine:
1. `retrieval_correctness`: Is the retrieved skill set more reasonable and better suited to the query after the update?
2. `application_fitness`: Are the primary skills more suitable for the query after the update, are the boundaries clearer, and are the guardrails safer?

Please compare before and after; no inference or benchmark inference is required. Make judgments based solely on the query and the retrieved skills.

Return only a single JSON object, in the following format:
{{
  "retrieval_better": "before",
  "application_better": "after",
  "reason": "..."
}}

Among them, retrieval_better / application_better can only take the values before / after / tie.

query:
{query}

before:
{before_json}

after:
{after_json}
""".strip()
