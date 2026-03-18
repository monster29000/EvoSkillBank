import os
import re
import json
import numpy as np
import time
import logging
import asyncio
from datetime import datetime
from agent_system.environments.env_manager import *
from openai import OpenAI, AsyncOpenAI
from omegaconf import OmegaConf
from examples.prompt_agent.utils import a_request_openai, a_vllm_request_openai

def build_env(env_name, env_num=1):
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
        manager_config = OmegaConf.create(
            {
                "env": {
                    "env_name": "alfworld/AlfredThorEnv",
                    "history_length": 10,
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

if __name__ == "__main__":

    # -------- logging ----------
    os.makedirs("logs/alfworld", exist_ok=True)
    log_fp = os.path.join(
        "logs/alfworld", f"run_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(message)s",
        handlers=[logging.FileHandler(log_fp, encoding="utf-8"), logging.StreamHandler()],
    )

    trajectory_fp = os.path.join(
        "logs/alfworld", f"trajectory_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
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
    env_manager = build_env(env_name, env_num)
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
            obs, rewards, dones, infos = env_manager.step(actions)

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
    )
    logging.info(f"Saved continuous trajectories to: {trajectory_fp}")
