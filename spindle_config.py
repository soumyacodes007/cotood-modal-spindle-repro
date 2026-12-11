from spindle.configs.qwen3_4b_lora_32k import Config as Qwen3_4BLora


class Config(Qwen3_4BLora):
    name = "cotood-qwen3-4b-lora"
    trainer_gpus_per_node = 1
    trainer_cpu = 16
    trainer_memory_mib = 65_536
    inference_min_replicas = 0
    inference_max_replicas = 1
    inference_scaledown_window_s = 120
    session_idle_timeout_s = 300
    pool_idle_timeout_s = 120


config = Config()
