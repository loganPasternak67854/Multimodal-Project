REPRODUCIBILITY APPENDIX

System Environment and Dependencies

All experiments were executed on macOS using Python 3.12.2 on CPU hardware. To reproduce the exact software environment, navigate to the project root directory, create an isolated virtual environment, and install the pinned dependencies from the lock file:

python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements-lock.txt

If regenerating the dependency lock file from an active environment, run:

python3 -m pip freeze > requirements-lock.txt

Core libraries used across data decoding, model training, verification, and telemetry include PyTorch, NumPy, PyYAML, Pytest, SoundFile, Librosa, Hugging Face Datasets, Transformers, and Pandas.

Deterministic Configuration and Hyperparameters

All training and evaluation scripts load deterministic settings from YAML configuration files located in configs/ (configs/smoke_test.yaml for synthetic validation and configs/cpu_train.yaml for AudioCaps benchmarks). Random number generation is seeded using seed: 42. 

Shared architectural and optimization parameters in configs/cpu_train.yaml are configured as follows: audio input dimension is 768, text input dimension is 768, shared projection dimension is 512, local softmax temperature tau_w is 0.25, LogSumExp pooling sharpness lse_lambda is 10.0, contrastive loss temperature tau is 0.07, CMSC soft-target interpolation weight beta is 0.3, optimizer is Adam with learning rate 0.001, batch size is 32.

Verification and Fault-Injection Suite

Before running dataset preparation or model training, execute the automated test suite and project verification script from the project root directory to confirm that both independent integrity checkers (ComputationalIntegrityChecker for numerical/geometric invariants and SemanticRetrievalChecker for representation diversity) catch injected faults and corrupted inputs:

python3 -m pytest tests/ -v

The unit test suite in tests/ validates L2 unit-norm bounds, zero-vector collapse rejection, cosine similarity [-1, 1] bounds, attention simplex unit-sum constraints, finite-value (NaN/Inf) detection, CMSC soft-target beta bounds, missing split file handling, corrupted NaN cache detection, and batch feature collapse detection.

Synthetic Smoke Test

To verify end-to-end forward/backward passes, batch logging, evaluation recall computation, and JSON experiment receipt generation on synthetic paired data (completing in a few seconds), run:

python3 -u -m src.train --config configs/smoke_test.yaml --model bi_lgmm

AudioCaps Dataset Preparation and Caching

To extract and cache the 8,000 training, 1,000 validation, and 1,000 test pairs from OpenSound/AudioCaps into memory-mapped NumPy arrays under ./data/audiocaps_cached using raw byte decoding (SoundFile/Librosa), run:

python3 -u prepare_audiocaps_data.py --dataset_id OpenSound/AudioCaps --output_dir ./data/audiocaps_cached --train_size 8000 --val_size 1000 --test_size 1000 --batch_size 32 --device cpu

This step creates train/, val/, and test/ subdirectories inside ./data/audiocaps_cached, each containing audio_embeddings.npy and text_embeddings.npy.

Model Training and Benchmarking

Run each of the three architectures on the cached AudioCaps splits from the project root using unbuffered Python output (-u) so per-batch progress and JSON telemetry receipts are recorded in experiments/:

python3 -u -m src.train --config configs/cpu_train.yaml --model mmt 2>&1 | tee train_mmt.log
python3 -u -m src.train --config configs/cpu_train.yaml --model asym_lgmm 2>&1 | tee train_asym_lgmm.log
python3 -u -m src.train --config configs/cpu_train.yaml --model bi_lgmm 2>&1 | tee train_bi_lgmm.log

Each run saves its best validation checkpoint (selected by mean R@1 across Text-to-Audio and Audio-to-Text retrieval) and writes a structured JSON receipt to experiments/ containing configuration parameters, parameter counts, epoch metrics, test recall scores, wall-clock duration, and peak resident set size (RSS) memory.

Results Aggregation

To evaluate saved model checkpoints directly into CSV format, run:

python3 -m src.eval_models_csv

hi