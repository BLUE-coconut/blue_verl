from modelscope import snapshot_download

model_name = "Qwen/Qwen3-1.7B"

download_path = "./llm_models"
snapshot_download(model_id=model_name, cache_dir=f"{download_path}/{model_name}")