import os
import re
import json
import numpy as np
import time
import logging
import asyncio
from collections import defaultdict
from datetime import datetime
from agent_system.environments.env_manager import *
from openai import OpenAI, AsyncOpenAI
from omegaconf import OmegaConf
from examples.prompt_agent.utils import a_request_openai, a_vllm_request_openai

def build_env(env_name, env_num=1, evo_out_dir=None):
    group_n = 1
    if env_name == "alfworld":
        # Test AlfWorldEnvironmentManager
        from agent_system.environments.env_package.alfworld import alfworld_projection
        from agent_system.environments.env_package.alfworld import build_alfworld_envs
        alf_config_path = os.path.join(os.path.dirname(__file__), '../../agent_system/environments/env_package/alfworld/configs/config_tw.yaml')
        env_kwargs = {
            'eval_dataset': os.getenv("eval_dataset", "eval_in_distribution"), # 'eval_in_distribution' or 'eval_out_of_distribution'
        }
        resources_per_worker = {"num_cpus": 0.05, "num_gpus": 0.0}
        envs = build_alfworld_envs(alf_config_path, seed=1, env_num=env_num, group_n=group_n, is_train=False, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        default_sqlite_path = os.path.join(evo_out_dir, "skillbank.db") if evo_out_dir else "logs/alfworld/skillbank.db"
        default_faiss_index_path = os.path.join(evo_out_dir, "skillbank.faiss") if evo_out_dir else "logs/alfworld/skillbank.faiss"
        default_faiss_meta_path = os.path.join(evo_out_dir, "skillbank_faiss_meta.json") if evo_out_dir else "logs/alfworld/skillbank_faiss_meta.json"

        manager_config = OmegaConf.create(
            {
                "env": {
                    "env_name": "alfworld/AlfredThorEnv",
                    "history_length": 10,
                    "use_evoskillbank": str(os.getenv("USE_EVOSKILLBANK", "0")).lower() in {"1", "true", "yes"},
                    "evoskillbank": {
                        "project_dir": "EvoSkillBank",
                        "sqlite_path": default_sqlite_path,
                        "skills_json_path": os.getenv("EVOSKILLBANK_SKILLS_JSON_PATH", "EvoSkillBank/skillbank.json"),
                        "top_k": int(os.getenv("EVOSKILLBANK_TOP_K", "5")),
                        "embed_model_path": os.getenv("EVOSKILLBANK_EMBED_MODEL_PATH", None),
                        "faiss_index_path": default_faiss_index_path,
                        "faiss_meta_path": default_faiss_meta_path,
                        "reset_on_init": str(os.getenv("EVOSKILLBANK_RESET_ON_INIT", "1")).lower() in {"1", "true", "yes"},
                    },
                }
            }
        )
        env_manager = AlfWorldEnvironmentManager(envs, alfworld_projection, manager_config)
    else:
        raise ValueError(f"Unsupported environment name: {env_name}")
    
    return env_manager

class Agent:
    def __init__(self, model_name="gpt-4o"):
        self.model_name = os.getenv("CHAT_MODEL")
        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL")
        )
        self.a_client = AsyncOpenAI(
            api_key=os.getenv("OPENAI_API_KEY"), 
            base_url=os.getenv("OPENAI_BASE_URL")
        )

    # def get_action_from_gpt(self, obs):
    #     response = self.client.chat.completions.create(
    #         model=self.model_name,
    #         messages=[
    #             {
    #                 "role": "user", 
    #                 "content": obs
    #             }
    #         ],
    #         temperature=0.4,
    #         n=1,
    #         stop=None
    #     )
    #     action = response.choices[0].message.content.strip()
    #     return action

    async def get_action_from_gpt(self, obs):
        response, cnt = "", 5
        while cnt > 0:
            cnt -= 1
            try:
                response = await self.a_client.chat.completions.create(
                    model=self.model_name, 
                    messages=[{"role": "user", "content": obs}], 
                    timeout=600.0, 
                    temperature=0.4,
                    n=1,
                    stop=None
                )
                content = response.choices[0].message.content
                token_usage = response.model_dump_json()
                raw_response = {"response": response, "content": content, "token_usage": token_usage}

                response = raw_response["content"]
                break
            except Exception as e:
                print(f"request failure {e}")
                await asyncio.sleep(1)
                continue

        return response
    

    async def a_get_action_from_gpt(self, obs):
        message = [{"role": "user", "content": obs}]
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key == "EMPTY":
            mode = "EMPTY"
        else:
            mode = "api"
        response, cnt = "", 5
        while cnt > 0:
            cnt -= 1
            try:
                if mode == "api":
                    raw_response = await a_request_openai(
                        message, model=os.getenv("CHAT_MODEL", "gpt-4.1"), temperature=0.4, n=1, stop=None
                    )
                    response = raw_response["content"]
                else:
                    raw_response = await a_vllm_request_openai(
                        message, model=os.getenv("CHAT_MODEL", "deepseek-v32"), temperature=0.4, n=1, stop=None
                    )
                response = raw_response["content"]
                break
            except Exception as e:
                print(f"request failure {e}")
                await asyncio.sleep(1)
                continue
        return response

def save_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
        
def extract_action(model_output):
    # Prefer parsing <action>...</action> for ALFWorld command execution.
    if not model_output:
        return "None"
    # match = re.search(r"<action>\s*(.*?)\s*</action>", model_output, flags=re.IGNORECASE | re.DOTALL)
    match = re.search(r"action>\s*(.*?)\s*</action>", model_output, flags=re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    
    # Fallback: use the full output if action tags are missing.
    return model_output.strip()

def dump_trajectory_checkpoint(path, env_name, agent, test_times, env_num, max_steps, tests, raw_episodes):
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
            "raw_episodes": raw_episodes,
        },
    )


def parse_alfworld_task_from_prompt(prompt_text: str) -> str:
    if not prompt_text:
        return ""
    match = re.search(r"Your task is to:\s*(.*)", prompt_text, flags=re.IGNORECASE)
    return match.group(1).strip() if match else ""


def build_evoskillbank_episodes(all_tests):
    episodes = []
    for test in all_tests:
        test_idx = test.get("test_idx", -1)
        for trace in test.get("episodes", []):
            init_prompt = ""
            if trace.get("messages"):
                init_prompt = trace["messages"][0].get("content", "")
            task_text = parse_alfworld_task_from_prompt(init_prompt)
            trajectory = []
            for step_id, msg in enumerate(trace.get("messages", [])):
                role = msg.get("role")
                if role not in {"system", "user", "assistant"}:
                    continue
                trajectory.append(
                    {
                        "step_id": step_id,
                        "role": role,
                        "content": msg.get("content", "") if role == "assistant" or role == "system" else msg.get("observation", ""),
                    }
                )

            won = bool(trace.get("won", False))
            final_info = trace.get("final_info", {}) or {}
            episodes.append(
                {
                    "episode_id": f"alfworld_t{test_idx}_e{trace.get('env_idx', -1)}",
                    "benchmark": "alfworld",
                    "task_family": "alfworld",
                    "query": task_text,
                    "environment": {
                        "env_name": "alfworld",
                        "model_name": os.getenv("CHAT_MODEL", "unknown"),
                    },
                    "retrieved_skills": trace.get("retrieved_skills", []),
                    "trajectory": trajectory,
                    "outcome": won,
                    "created_at": datetime.now().isoformat(),
                }
            )
    return episodes


def extract_retrieved_skill_ids(env_manager, env_idx):
    if not hasattr(env_manager, "retrieved_memories"):
        return []
    memories = getattr(env_manager, "retrieved_memories", None)
    if memories is None or env_idx >= len(memories):
        return []

    skill_ids = []
    skills = memories[env_idx].get("skills", []) if isinstance(memories[env_idx], dict) else []
    for skill in skills:
        skill_id = skill.get("skill_id")
        if skill_id:
            skill_ids.append(skill_id)
    if skills and not skill_ids:
        logging.warning(
            "Retrieved skills exist but no skill_id found; please expose skill_id from retrieve() result."
        )
    return skill_ids

if __name__ == "__main__":
    run_ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    evo_base_dir = os.getenv("EVOSKILLBANK_EVOLUTION_OUT_DIR", "logs/alfworld/evoskillbank")
    evo_out_dir = os.path.join(evo_base_dir, f"run_outputs_{run_ts}")
    os.makedirs(evo_out_dir, exist_ok=True)

    # -------- logging ----------
    log_fp = os.path.join(evo_out_dir, f"run_log_{run_ts}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(message)s",
        handlers=[logging.FileHandler(log_fp, encoding="utf-8"), logging.StreamHandler()],
    )

    trajectory_fp = os.path.join(evo_out_dir, f"trajectory_{run_ts}.json")
    logging.info(f"Trajectory jsonl path: {trajectory_fp}")

    # -------- Parameters ----------
    max_steps = 50
    # env_num = 140 if os.getenv("eval_dataset", "eval_in_distribution") == "eval_in_distribution" else 134
    env_num = 200
    test_times = 3
    env_name = "alfworld" 

    # Keywords for 6 subtasks
    TASKS = [
        "pick_and_place",
        "pick_two_obj_and_place",
        "look_at_obj_in_light",
        "pick_heat_then_place_in_recep",
        "pick_cool_then_place_in_recep",
        "pick_clean_then_place_in_recep",
    ]

    # -------- Environment and agent setup ----------
    env_manager = build_env(env_name, env_num, evo_out_dir=evo_out_dir)
    agent = Agent()

    # Accumulated statistics
    overall_success_rates = []         # Overall success per round
    task_success_history = defaultdict(list)  # Subtask success per round

    all_tests = []

    # ======================= Main Loop =======================
    for test_idx in range(test_times):
        logging.info(f"\n========== Start test {test_idx} ==========")
        start_time = time.time()
        
        kwargs = {}
        obs, infos = env_manager.reset(kwargs)
        env_dones = [False] * env_num

        # One continuous dialogue per environment in this test.
        episode_traces = []
        for i in range(env_num):
            init_prompt = obs["text"][i] if "text" in obs else ""
            episode_traces.append(
                {
                    "test_idx": test_idx,
                    "env_idx": i,
                    "won": None,
                    "retrieved_skills": extract_retrieved_skill_ids(env_manager, i),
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
        overall_success_this_round = np.zeros(env_num, dtype=bool)
        task_success_cnt = defaultdict(int)
        task_total_cnt = defaultdict(int)

        for step_idx in range(max_steps):
            logging.info(f"Step {step_idx}; Dones ({np.array(env_dones).sum().item()}/{env_num}); SR {overall_success_this_round.mean().item()}")

            # --- Assemble actions ---
            # actions = []
            # for i in range(env_num):
            #     if env_dones[i]:
            #         actions.append("None")
            #     else:
            #         actions.append(agent.get_action_from_gpt(obs["text"][i]))
            idxs = [i for i in range(env_num) if not env_dones[i]]
            actions = ["None"] * env_num
            async def _runner():
                if os.getenv("OPENAI_BASE_URL"):
                    tasks = [agent.get_action_from_gpt(obs["text"][i]) for i in idxs]
                else: 
                    tasks = [agent.a_get_action_from_gpt(obs["text"][i]) for i in idxs]
                return await asyncio.gather(*tasks)

            results = asyncio.run(_runner())
            for i, result in zip(idxs, results):
                actions[i] = result

            for idx, act in enumerate(actions):
                episode_traces[idx]["messages"].append({
                    "role": "assistant",
                    "content": act,
                    "action": extract_action(act),
                })


            # --- Environment stepping ---
            obs, rewards, dones, infos, text_obs = env_manager.step(actions)

            for i in range(env_num):
                model_result = actions[i]
                if model_result is not None:
                    episode_traces[i]["steps"] += 1
                    episode_traces[i]["messages"].append(
                        {
                            "role": "user",
                            "content": obs["text"][i] if "text" in obs else "",
                            "reward": rewards[i] if i < len(rewards) else None,
                            "done": bool(dones[i]) if i < len(dones) else None,
                            "won": bool(infos[i].get("won", False)) if i < len(infos) else None,
                            "observation": text_obs[i],
                        }
                    )

            # --- Determine endings and successes ---
            for i in range(env_num):
                if env_dones[i]:
                    continue

                if dones[i]:
                    env_dones[i] = True
                    won = bool(infos[i].get("won", False))
                    overall_success_this_round[i] = won

                    episode_traces[i]["won"] = won
                    episode_traces[i]["final_info"] = infos[i] if i < len(infos) else {}


                    # Parse task type
                    gamefile = infos[i].get("extra.gamefile", "")
                    matched = False
                    for task in TASKS:
                        if task in gamefile:
                            task_total_cnt[task] += 1
                            if won:
                                task_success_cnt[task] += 1
                            matched = True
                            break
                    if not matched:
                        # Unrecognized tasks are also counted in total
                        task_total_cnt["other"] += 1
                        if won:
                            task_success_cnt["other"] += 1

            if all(env_dones):
                logging.info("All environments finished early!")
                break

        # -------- Single round results --------
        round_success_rate = overall_success_this_round.mean()
        overall_success_rates.append(round_success_rate)

        logging.info(f"Test {test_idx} overall success: {round_success_rate:.4f}")

        for task in TASKS + ["other"]:
            if task_total_cnt.get(task, 0) > 0:
                rate = task_success_cnt[task] / task_total_cnt[task]
                task_success_history[task].append(rate)
                logging.info(
                    f"    {task:<35s}: {rate:.4f} "
                    f"({task_success_cnt[task]}/{task_total_cnt[task]})"
                )

        logging.info(
            f"Test {test_idx} time elapsed: {time.time() - start_time:.2f}s\n"
        )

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
            env_num,
            max_steps,
            all_tests,
            build_evoskillbank_episodes(all_tests),
        )
        saved_episode_count = sum(len(t.get("episodes", [])) for t in all_tests)
        logging.info(
            f"Trajectory checkpoint saved after test {test_idx}: "
            f"{len(all_tests)} tests, {saved_episode_count} episodes"
        )

    # ======================= Final Summary =======================
    logging.info("=============== Final Summary ===============")
    logging.info(
        f"Total tests: {test_times} | Envs / test: {env_num} | Total envs: {env_num * test_times}"
    )
    logging.info(
        f"Overall success avg ± std: "
        f"{np.mean(overall_success_rates):.4f} ± {np.std(overall_success_rates):.4f}"
    )

    for task in TASKS + ["other"]:
        if task_success_history.get(task):
            logging.info(
                f"{task:<35s}: "
                f"{np.mean(task_success_history[task]):.4f} ± "
                f"{np.std(task_success_history[task]):.4f}"
            )

    # Final save (same schema as checkpoints).
    dump_trajectory_checkpoint(
        trajectory_fp,
        env_name,
        agent,
        test_times,
        env_num,
        max_steps,
        all_tests,
        build_evoskillbank_episodes(all_tests),
    )
    logging.info(f"Saved continuous trajectories to: {trajectory_fp}")

    use_evoskillbank = str(os.getenv("USE_EVOSKILLBANK", "0")).lower() in {"1", "true", "yes"}
    enable_evolution = str(os.getenv("EVOSKILLBANK_ENABLE_EVOLUTION", "0")).lower() in {"1", "true", "yes"}
    if use_evoskillbank and enable_evolution and hasattr(env_manager, "maybe_run_evoskillbank_evolution"):
        episodes = build_evoskillbank_episodes(all_tests)
        logging.info(
            f"Start EvoSkillBank evolution with {len(episodes)} episodes, out_dir={evo_out_dir}"
        )
        evo_result = env_manager.maybe_run_evoskillbank_evolution(
            episodes=episodes,
            out_dir=evo_out_dir,
            run_ts=run_ts,
        )
        if evo_result is None:
            logging.warning("EvoSkillBank evolution returned no result.")
        else:
            exported_skillbank = {}
            if hasattr(env_manager, "evoskillbank_memory") and env_manager.evoskillbank_memory is not None:
                exported_skillbank = env_manager.evoskillbank_memory.export_skillbank_snapshot(
                    out_dir=evo_out_dir,
                    run_ts=run_ts,
                )
                logging.info(
                    f"Exported merged skillbank snapshot: all={exported_skillbank.get('all', '')}"
                )

                if str(os.getenv("EVOSKILLBANK_OVERWRITE_SKILLS_JSON", "0")).lower() in {"1", "true", "yes"}:
                    target_json = os.getenv("EVOSKILLBANK_SKILLS_JSON_PATH", "")
                    if target_json:
                        with open(exported_skillbank["all"], "r", encoding="utf-8") as f:
                            merged_skills = json.load(f)
                        with open(target_json, "w", encoding="utf-8") as f:
                            json.dump(merged_skills, f, ensure_ascii=False, indent=2)
                        logging.info(f"Overwrote EVOSKILLBANK_SKILLS_JSON_PATH with merged skillbank: {target_json}")

            evo_summary_path = os.path.join(evo_out_dir, f"evolution_summary_{run_ts}.json")
            save_json(
                evo_summary_path,
                {
                    "run_ts": run_ts,
                    "episodes": len(episodes),
                    "distilled_experiences": len(evo_result.get("distilled", [])),
                    "mature_clusters": len(evo_result.get("mature_clusters", [])),
                    "generated_skills": len(evo_result.get("all_generated_skills", [])),
                    "promotion_batches": len(evo_result.get("all_promotion_results", [])),
                    "files": evo_result.get("files", {}),
                    "exported_skillbank": exported_skillbank,
                },
            )
            logging.info(f"EvoSkillBank evolution done. Summary saved: {evo_summary_path}")
