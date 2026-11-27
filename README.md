# SignBench

Robustness benchmark for traffic sign classification (GTSRB subset): SIFT/BoVW/SVM vs. CNN vs. ViT under image corruptions.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
kaggle datasets download -d meowmeowmeowmeowmeow/gtsrb-german-traffic-sign -p data/gtsrb --unzip
```
