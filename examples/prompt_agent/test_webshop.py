import os
import re
import json
import random
import numpy as np
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from agent_system.environments.env_manager import *
from openai import OpenAI
from omegaconf import OmegaConf


def build_env(env_name, env_num=1, seed=0):
    group_n = 1
    if "webshop" in env_name.lower():
        from agent_system.environments.env_package.webshop import webshop_projection
        from agent_system.environments.env_package.webshop import build_webshop_envs

        data_dir = os.path.join(
            os.path.dirname(__file__),
            "../../agent_system/environments/env_package/webshop/webshop/data",
        )
        use_small = os.getenv("WEBSHOP_USE_SMALL", "1") == "1"
        human_goals = os.getenv("WEBSHOP_HUMAN_GOALS", "0") == "1"
        if use_small:
            file_path = os.path.join(data_dir, "items_shuffle_1000.json")
            attr_path = os.path.join(data_dir, "items_ins_v2_1000.json")
        else:
            file_path = os.path.join(data_dir, "items_shuffle.json")
            attr_path = os.path.join(data_dir, "items_ins_v2.json")

        env_kwargs = {
            "observation_mode": "text",
            "num_products": None,
            "human_goals": human_goals,
            "file_path": file_path,
            "attr_path": attr_path,
        }
        resources_per_worker = {"num_cpus": 0.05, "num_gpus": 0.0}
        envs = build_webshop_envs(
            seed=seed,
            env_num=env_num,
            group_n=group_n,
            is_train=False,
            env_kwargs=env_kwargs,
            resources_per_worker=resources_per_worker,
        )
        manager_config = OmegaConf.create(
            {
                "env": {
                    "env_name": "webshop/WebAgentTextEnv-v0",
                    "history_length": 10,
                }
            }
        )
        env_manager = WebshopEnvironmentManager(envs, webshop_projection, manager_config)
    else:
        raise ValueError(f"Unsupported environment name: {env_name}")

    return env_manager


class Agent:
    def __init__(self, model_name="gpt-4o"):
        self.model_name = os.environ["CHAT_MODEL"]
        self.client = OpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            base_url=os.environ["OPENAI_BASE_URL"],
        )
        self.max_retries = int(os.getenv("LLM_MAX_RETRIES", "4"))
        self.base_backoff_s = float(os.getenv("LLM_BASE_BACKOFF_S", "0.8"))
        self.max_backoff_s = float(os.getenv("LLM_MAX_BACKOFF_S", "8.0"))
        self.request_timeout_s = float(os.getenv("LLM_REQUEST_TIMEOUT_S", "60"))
        self.retry_jitter_ratio = float(os.getenv("LLM_RETRY_JITTER_RATIO", "0.2"))

    def _extract_action(self, model_output):
        # Prefer parsing <action>...</action> for WebShop command execution.
        if not model_output:
            return "None"
        match = re.search(
            r"action>\s*(.*?)\s*</action>",
            model_output,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match:
            return match.group(1).strip()
        # Fallback: use the full output if action tags are missing.
        return model_output.strip()

    def _is_retryable_error(self, err):
        status_code = getattr(err, "status_code", None)
        if status_code in (408, 409, 429, 500, 502, 503, 504):
            return True
        err_text = str(err).lower()
        retryable_keywords = [
            "rate limit",
            "timeout",
            "temporarily",
            "overloaded",
            "connection reset",
            "connection aborted",
            "server error",
            "too many requests",
        ]
        return any(keyword in err_text for keyword in retryable_keywords)

    def _retry_backoff(self, attempt_idx):
        exp_backoff = self.base_backoff_s * (2**attempt_idx)
        bounded_backoff = min(self.max_backoff_s, exp_backoff)
        jitter = bounded_backoff * self.retry_jitter_ratio * random.random()
        return bounded_backoff + jitter

    def get_action_from_gpt(self, obs):
        last_err = None
        for attempt_idx in range(self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {
                            "role": "user",
                            "content": obs,
                        }
                    ],
                    temperature=0.4,
                    n=1,
                    stop=None,
                    timeout=self.request_timeout_s,
                )
                raw_output = (response.choices[0].message.content or "").strip()
                action = self._extract_action(raw_output)
                return {
                    "action": action,
                    "raw_output": raw_output,
                    "finish_reason": response.choices[0].finish_reason,
                    "usage": dict(response.usage) if response.usage is not None else None,
                }
            except Exception as e:
                last_err = e
                if attempt_idx >= self.max_retries or not self._is_retryable_error(e):
                    break
                sleep_s = self._retry_backoff(attempt_idx)
                logging.warning(
                    f"LLM call retry {attempt_idx + 1}/{self.max_retries}; "
                    f"sleep={sleep_s:.2f}s; reason={repr(e)}"
                )
                time.sleep(sleep_s)

        logging.error(f"LLM request failed after retries: {repr(last_err)}")
        return {
            "action": "None",
            "raw_output": "",
            "finish_reason": "error",
            "usage": None,
        }

    def get_actions_from_gpt_parallel(self, obs_texts, max_workers=32):
        results = [None] * len(obs_texts)
        worker_num = max(1, min(max_workers, len(obs_texts)))
        with ThreadPoolExecutor(max_workers=worker_num) as executor:
            future_to_idx = {
                executor.submit(self.get_action_from_gpt, obs_text): idx
                for idx, obs_text in enumerate(obs_texts)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    logging.exception(f"LLM request failed at batch index {idx}: {e}")
                    results[idx] = {
                        "action": "None",
                        "raw_output": "",
                        "finish_reason": "error",
                        "usage": None,
                    }
        return results


def save_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)


def dump_trajectory_checkpoint(path, env_name, agent, test_times, env_num, max_steps, tests):
    saved_episode_count = sum(len(t.get("episodes", [])) for t in tests)
    save_json(
        path,
        {
            "meta": {
                "env_name": env_name,
                "model_name": agent.model_name,
                "test_times": test_times,
                "env_num": env_num,
                "max_steps": max_steps,
                "created_at": datetime.now().isoformat(),
                "saved_test_count": len(tests),
                "saved_episode_count": saved_episode_count,
            },
            "tests": tests,
        },
    )


def infer_webshop_total_episodes(probe_env_manager):
    envs = getattr(probe_env_manager, "envs", None)
    if envs is None:
        return 0
    goal_idxs = getattr(envs, "goal_idxs", None)
    if goal_idxs is None:
        return 0
    return len(goal_idxs)


if __name__ == "__main__":
    # -------- logging ----------
    os.makedirs("logs/webshop", exist_ok=True)
    log_fp = os.path.join(
        "logs/webshop", f"run_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    trajectory_fp = os.path.join(
        "logs/webshop", f"trajectory_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(message)s",
        handlers=[logging.FileHandler(log_fp, encoding="utf-8"), logging.StreamHandler()],
    )
    logging.info(f"Trajectory json path: {trajectory_fp}")

    # -------- Parameters ----------
    max_steps = int(os.getenv("WEBSHOP_MAX_STEPS", "15"))
    max_env_num = int(os.getenv("WEBSHOP_MAX_ENV_NUM", "200"))
    env_name = os.getenv("WEBSHOP_ENV_NAME", "Webshop")
    webshop_seed = int(os.getenv("WEBSHOP_SEED", "0"))
    llm_max_workers = int(os.getenv("LLM_MAX_WORKERS", "32"))
    total_episodes = int(os.getenv("WEBSHOP_TOTAL_EPISODES", "0"))
    probe_env_manager = build_env(env_name, env_num=1, seed=webshop_seed)
    try:
        all_goal_indices = list(getattr(probe_env_manager.envs, "goal_idxs", []))
        inferred_total = infer_webshop_total_episodes(probe_env_manager)
    finally:
        try:
            probe_env_manager.close()
        except Exception:
            pass
    if total_episodes <= 0:
        total_episodes = inferred_total
    if total_episodes <= 0:
        raise ValueError(
            "Failed to infer WebShop total episodes. "
            "Set WEBSHOP_TOTAL_EPISODES explicitly."
        )
    if not all_goal_indices:
        raise ValueError("No available WebShop goal indices.")
    if total_episodes > len(all_goal_indices):
        raise ValueError(
            f"Requested total_episodes={total_episodes}, but only "
            f"{len(all_goal_indices)} unique goals are available."
        )
    # Deterministic one-pass goal list (each goal is used exactly once).
    all_goal_indices = all_goal_indices[:total_episodes]
    batch_plan = []
    remaining = total_episodes
    while remaining > 0:
        cur = min(max_env_num, remaining)
        batch_plan.append(cur)
        remaining -= cur
    test_times = len(batch_plan)
    batch_plan_detail = ", ".join(f"{i + 1}:{n}" for i, n in enumerate(batch_plan))
    logging.info(
        f"Auto batch plan (max {max_env_num}/batch): {batch_plan}; total={total_episodes}"
    )
    logging.info(f"Batch plan detail: {batch_plan_detail}")

    # -------- Agent setup ----------
    agent = Agent()

    # Accumulated statistics
    overall_success_rates = []
    overall_task_scores = []
    all_tests = []

    # ======================= Main Loop =======================
    cursor = 0
    for test_idx, active_env_num in enumerate(batch_plan):
        logging.info(
            f"\n========== Start batch {test_idx + 1}/{test_times} "
            f"(active={active_env_num}) =========="
        )
        start_time = time.time()

        batch_goal_indices = all_goal_indices[cursor : cursor + active_env_num]
        cursor += active_env_num

        env_manager = build_env(env_name, active_env_num, seed=webshop_seed)
        kwargs = {"goal_indices": batch_goal_indices}
        obs, infos = env_manager.reset(kwargs)
        env_dones = [False] * active_env_num

        # One continuous dialogue per environment in this test.
        episode_traces = []
        for i in range(active_env_num):
            init_prompt = obs["text"][i] if "text" in obs else ""
            episode_traces.append(
                {
                    "test_idx": test_idx,
                    "env_idx": i,
                    "won": None,
                    "task_score": 0.0,
                    "steps": 0,
                    "messages": [
                        {
                            "role": "system",
                            "content": init_prompt,
                        }
                    ],
                    "final_info": infos[i] if i < len(infos) else {},
                }
            )

        # Statistics for single round
        overall_success_this_round = np.zeros(active_env_num, dtype=bool)
        overall_score_this_round = np.zeros(active_env_num, dtype=float)

        for step_idx in range(max_steps):
            logging.info(
                f"Step {step_idx}; Dones ({np.array(env_dones[:active_env_num]).sum().item()}/{active_env_num}); "
                f"SR {overall_success_this_round.mean().item():.4f}"
            )

            # --- Assemble actions ---
            actions = []
            current_obs_texts = []
            model_outputs = []
            active_indices = []
            active_obs_texts = []
            for i in range(active_env_num):
                if env_dones[i]:
                    actions.append("None")
                    current_obs_texts.append(None)
                    model_outputs.append(None)
                else:
                    current_obs_text = obs["text"][i]
                    active_indices.append(i)
                    active_obs_texts.append(current_obs_text)
                    actions.append("None")
                    current_obs_texts.append(current_obs_text)
                    model_outputs.append(None)

            if active_obs_texts:
                agent_results = agent.get_actions_from_gpt_parallel(
                    active_obs_texts, max_workers=llm_max_workers
                )
                for idx_in_batch, env_idx in enumerate(active_indices):
                    agent_result = agent_results[idx_in_batch]
                    # Keep full model output for projection parser (<think>/<action> validation).
                    actions[env_idx] = agent_result["raw_output"] or agent_result["action"]
                    model_outputs[env_idx] = agent_result
                    episode_traces[env_idx]["messages"].append(
                        {
                            "role": "assistant",
                            "content": agent_result["raw_output"],
                            "action": agent_result["action"],
                        }
                    )

            # --- Environment stepping ---
            obs, rewards, dones, infos = env_manager.step(actions)
            for i in range(active_env_num):
                model_result = model_outputs[i]
                if model_result is not None:
                    episode_traces[i]["steps"] += 1
                    episode_traces[i]["messages"].append(
                        {
                            "role": "user",
                            "content": obs["text"][i] if "text" in obs else "",
                            "reward": rewards[i] if i < len(rewards) else None,
                            "done": bool(dones[i]) if i < len(dones) else None,
                            "won": bool(infos[i].get("won", False)) if i < len(infos) else None,
                            "task_score": float(infos[i].get("task_score", 0.0))
                            if i < len(infos)
                            else None,
                        }
                    )

            # --- Determine endings and successes ---
            for i in range(active_env_num):
                if env_dones[i]:
                    continue

                if dones[i]:
                    env_dones[i] = True
                    won = bool(infos[i].get("won", False))
                    task_score = float(infos[i].get("task_score", 0.0))
                    overall_success_this_round[i] = won
                    overall_score_this_round[i] = task_score
                    episode_traces[i]["won"] = won
                    episode_traces[i]["task_score"] = task_score
                    episode_traces[i]["final_info"] = infos[i] if i < len(infos) else {}

            if all(env_dones[:active_env_num]):
                logging.info("All environments finished early!")
                break

        # -------- Single round results --------
        round_success_rate = overall_success_this_round.mean()
        round_avg_task_score = overall_score_this_round.mean()
        overall_success_rates.append(round_success_rate)
        overall_task_scores.append(round_avg_task_score)

        logging.info(f"Batch {test_idx + 1} overall success: {round_success_rate:.4f}")
        logging.info(f"Batch {test_idx + 1} avg task score: {round_avg_task_score:.4f}")
        logging.info(f"Batch {test_idx + 1} time elapsed: {time.time() - start_time:.2f}s\n")
        env_manager.close()

        all_tests.append(
            {
                "test_idx": test_idx,
                "episodes": episode_traces,
            }
        )
        dump_trajectory_checkpoint(
            trajectory_fp,
            env_name,
            agent,
            test_times,
            max_env_num,
            max_steps,
            all_tests,
        )
        saved_episode_count = sum(len(t.get("episodes", [])) for t in all_tests)
        logging.info(
            f"Trajectory checkpoint saved after batch {test_idx + 1}: "
            f"{len(all_tests)} batches, {saved_episode_count} episodes"
        )

    # ======================= Final Summary =======================
    logging.info("=============== Final Summary ===============")
    logging.info(
        f"Total batches: {test_times} | Max env / batch: {max_env_num} | "
        f"Planned episodes: {total_episodes}"
    )
    logging.info(
        f"Overall success avg +- std: "
        f"{np.mean(overall_success_rates):.4f} +- {np.std(overall_success_rates):.4f}"
    )
    logging.info(
        f"Task score avg +- std: "
        f"{np.mean(overall_task_scores):.4f} +- {np.std(overall_task_scores):.4f}"
    )

    # Final save (same schema as checkpoints).
    dump_trajectory_checkpoint(
        trajectory_fp,
        env_name,
        agent,
        test_times,
        max_env_num,
        max_steps,
        all_tests,
    )
    logging.info(f"Saved continuous trajectories to: {trajectory_fp}")
