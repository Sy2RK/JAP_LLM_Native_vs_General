import os
import time
from core.config_loader import load_all_configs
from tests.test1_qa import run_test1
from tests.test2_generation import run_test2
from tests.test3_correction import run_test3


def main():
    models_cfg, eval_cfg, paths_cfg = load_all_configs()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    outputs_root = paths_cfg.get("outputs_root", "outputs")
    run_dir = os.path.join(outputs_root, timestamp)
    os.makedirs(run_dir, exist_ok=True)

    final_scores = {}  # {model_id: {"test1": ..., "test2": ..., ...}}

    # test1
    if eval_cfg["tests"]["test1_qa"]["enabled"]:
        print("[*] Running Test1: QA")
        test1_out_dir = os.path.join(run_dir, "test1_qa")
        os.makedirs(test1_out_dir, exist_ok=True)
        summary1 = run_test1(
            models_cfg=models_cfg,
            data_path=paths_cfg["data"]["test1_qa"],
            output_dir=test1_out_dir,
        )
        for mid, info in summary1.items():
            final_scores.setdefault(mid, {})["test1_qa"] = info

    # test2
    if eval_cfg["tests"]["test2_generation"]["enabled"]:
        print("[*] Running Test2: Generation")
        test2_out_dir = os.path.join(run_dir, "test2_generation")
        os.makedirs(test2_out_dir, exist_ok=True)
        summary2 = run_test2(
            models_cfg=models_cfg,
            eval_cfg=eval_cfg,
            data_path=paths_cfg["data"]["test2_generation"],
            output_dir=test2_out_dir,
        )
        for mid, info in summary2.items():
            final_scores.setdefault(mid, {})["test2_generation"] = info

    # test3
    if eval_cfg["tests"]["test3_correction"]["enabled"]:
        print("[*] Running Test3: Correction")
        test3_out_dir = os.path.join(run_dir, "test3_correction")
        os.makedirs(test3_out_dir, exist_ok=True)
        summary3 = run_test3(
            models_cfg=models_cfg,
            eval_cfg=eval_cfg,
            data_path=paths_cfg["data"]["test3_correction"],
            output_dir=test3_out_dir,
        )
        for mid, info in summary3.items():
            final_scores.setdefault(mid, {})["test3_correction"] = info

    # 计算各模型的最终加权分（这里只是骨架，可以后续再加）
    # 现在先简单打印测试项的平均分，后续你可以把 judge 的得分整合进来
    print("\n=== Summary (per model) ===")
    for mid, tests in final_scores.items():
        print(f"Model {mid}:")
        for tname, info in tests.items():
            print(f"  {tname}: {info}")
        print()


if __name__ == "__main__":
    main()
