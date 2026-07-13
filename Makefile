.PHONY: help install splits baseline train-cnn train-frozen train-finetune train-focal train-gradcam-aug evaluate-test gradcam app test clean

help:
	@echo "Pneumonia Detection — common tasks"
	@echo ""
	@echo "  make install            Install the package (editable) + dependencies"
	@echo "  make splits             Build stratified train/val/test manifests"
	@echo "  make baseline           Compute the majority-class baseline row"
	@echo "  make train-cnn          Phase 1: small CNN from scratch"
	@echo "  make train-frozen       Phase 2: EfficientNet-B0, frozen backbone"
	@echo "  make train-finetune     Phase 2: EfficientNet-B0, fine-tuned"
	@echo "  make train-focal        Phase 3: fine-tuned + focal loss"
	@echo "  make train-gradcam-aug  Phase 4: + Grad-CAM-guided augmentation"
	@echo "  make evaluate-test CKPT=path/to.pth   Evaluate ONCE on the held-out test set"
	@echo "  make gradcam CKPT=path/to.pth         Grad-CAM audit over test images"
	@echo "  make app CKPT=path/to.pth             Launch the Streamlit demo"
	@echo "  make test               Run the unit tests"

install:
	pip install -e ".[dev,app]"

splits:
	python scripts/prepare_splits.py --config configs/default.yaml

baseline:
	python scripts/baseline_majority.py --config configs/default.yaml

train-cnn:
	python scripts/train.py --config configs/cnn_scratch.yaml

train-frozen:
	python scripts/train.py --config configs/effnet_frozen.yaml

train-finetune:
	python scripts/train.py --config configs/effnet_finetune.yaml

train-focal:
	python scripts/train.py --config configs/effnet_focal.yaml

train-gradcam-aug:
	python scripts/train.py --config configs/effnet_gradcam_aug.yaml

evaluate-test:
	python scripts/evaluate.py --config configs/default.yaml --checkpoint $(CKPT) --split test

gradcam:
	python scripts/gradcam_audit.py --config configs/default.yaml --checkpoint $(CKPT)

app:
	streamlit run app/streamlit_app.py -- --checkpoint $(CKPT)

test:
	pytest

clean:
	rm -rf reports/gradcam/*.png reports/figures/*.png reports/*.json
	find . -type d -name __pycache__ -exec rm -rf {} +
