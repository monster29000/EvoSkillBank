import asyncio
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

from evoskill_singlefile import EmbeddingClient, LLMClient, SkillEvolutionRunner
from skillbank_governance import SkillBankStore

async def main():
    run_ts = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    os.makedirs("results", exist_ok=True)
    out_dir = os.path.join("results", f"run_outputs_{run_ts}")
    os.makedirs(out_dir, exist_ok=True)

    with open("skillbank.json", "r", encoding="utf-8") as f:
        skillbank_json = json.load(f)
    with open("raw_episodes.json", "r", encoding="utf-8") as f:
        episodes = json.load(f)

    sqlite_path = os.path.join(out_dir, f"skillbank_{run_ts}.db")
    store = SkillBankStore(sqlite_path=sqlite_path)

    existing_active_skills = store.list_skills(status_filter=["active"])
    existing_deprecated_skills = store.list_skills(status_filter=["deprecated"])
    if not existing_active_skills and not existing_deprecated_skills:
        store.insert_initial_skills(skillbank_json)

    runner = SkillEvolutionRunner(
        store=store,
        llm=LLMClient(),
        embedder=EmbeddingClient(),
        out_dir=out_dir,
        run_ts=run_ts,
    )
    # store.set_eval_queries(runner.build_eval_query_subset(episodes))
    evolution_result = await runner.evolution(episodes)

    final_active_skills = store.list_skills(status_filter=["active"])
    final_deprecated_skills = store.list_skills(status_filter=["deprecated"])
    active_path = os.path.join(out_dir, f"skillbank_active_{run_ts}.json")
    deprecated_path = os.path.join(out_dir, f"skillbank_deprecated_{run_ts}.json")
    all_path = os.path.join(out_dir, f"skillbank_all_{run_ts}.json")

    with open(active_path, "w", encoding="utf-8") as f:
        json.dump(final_active_skills, f, ensure_ascii=False, indent=4)
    with open(deprecated_path, "w", encoding="utf-8") as f:
        json.dump(final_deprecated_skills, f, ensure_ascii=False, indent=4)
    with open(all_path, "w", encoding="utf-8") as f:
        json.dump(final_active_skills + final_deprecated_skills, f, ensure_ascii=False, indent=4)

    summary = {
        "run_ts": run_ts,
        "out_dir": out_dir,
        "episodes": len(episodes),
        "distilled_experiences": len(evolution_result["distilled"]),
        "mature_clusters": len(evolution_result["mature_clusters"]),
        "generated_skills": len(evolution_result["all_generated_skills"]),
        "promotion_batches": len(evolution_result["all_promotion_results"]),
        "final_active_skills": len(final_active_skills),
        "final_deprecated_skills": len(final_deprecated_skills),
        "files": {
            **evolution_result["files"],
            "skillbank_active": active_path,
            "skillbank_deprecated": deprecated_path,
            "skillbank_all": all_path,
            "sqlite_db": sqlite_path,
        },
    }

    summary_path = os.path.join(out_dir, f"run_summary_{run_ts}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)

    print("=== Pipeline finished ===")
    print(json.dumps(summary, ensure_ascii=False, indent=4))


if __name__ == "__main__":
    asyncio.run(main())
