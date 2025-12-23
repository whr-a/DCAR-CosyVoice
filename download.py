from modelscope import snapshot_download

model_dir = snapshot_download('iic/CosyVoice2-0.5B', 
                              local_dir='pretrain_models_cosyvoice2/CosyVoice2-0.5B')
print(f"Model downloaded to: {model_dir}")