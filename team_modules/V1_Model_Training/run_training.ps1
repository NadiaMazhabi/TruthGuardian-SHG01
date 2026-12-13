$ErrorActionPreference = "Stop"
python train_baseline.py --data_dir "C:\TG\datasets\prepared" --output_dir "C:\TG\models\baseline"
python train_transformer.py --data_dir "C:\TG\datasets\prepared" --output_dir "C:\TG\models\distilbert_multitask"
