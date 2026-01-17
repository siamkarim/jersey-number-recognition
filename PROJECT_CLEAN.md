# Jersey Number Recognition - Clean Project

## ✅ Clean Project Structure

This is a clean, production-ready codebase for temporal jersey number recognition.

```
Assessment-ML/
├── data_loader.py          # Sequence-based data loading
├── model.py                # CNN-GRU architecture
├── train.py                # Training script
├── evaluate.py             # Evaluation script
├── utils.py                # Helper functions
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── .gitignore             # Git ignore rules
├── checkpoints/           # Trained model weights (gitignored)
├── logs/                  # TensorBoard logs (gitignored)
├── evaluation_results/    # Evaluation outputs (gitignored)
└── tests/                 # Unit tests
```

## 🚀 Quick Start

### 1. Setup Environment
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Train Model
```bash
python train.py --epochs 50 --batch_size 16
```

### 3. Evaluate Model
```bash
python evaluate.py --checkpoint_path checkpoints/best_model.pth
```

## 📊 Results

- **Accuracy:** 91.69%
- **Model Size:** 1.13M parameters
- **Temporal Improvement:** +78.36% over single-frame

## 📝 Git Ready

The project is clean and ready for Git:
- All submission files removed
- `.gitignore` configured
- Only essential code files remain

### Initialize Git Repository
```bash
git init
git add .
git commit -m "Initial commit: Temporal jersey number recognition"
```

## 📄 License

This project was developed as part of the Acme AI Ltd. technical assessment.
