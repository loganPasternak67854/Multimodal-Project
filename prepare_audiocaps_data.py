import argparse
import io
import json
import logging
import os
from typing import List, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from datasets import Audio, load_dataset
from tqdm import tqdm
from transformers import BertModel, BertTokenizer, ClapAudioModel, ClapFeatureExtractor

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("PrepareAudioCaps")


class DualFeatureExtractor:
    """
    Extracts local sequence embeddings for Audio (HT-SAT, 768-d) and Text (BERT, 768-d)
    matching Section 2 of Wang et al. (ICASSP 2024) and Section 3/5 of the proposal.
    """

    def __init__(
        self,
        max_audio_frames: int = 64,
        max_text_tokens: int = 30,
        device: str = "cpu",
    ):
        self.max_audio_frames = max_audio_frames
        self.max_text_tokens = max_text_tokens
        self.device = torch.device(device)

        logger.info("Loading BERT tokenizer and encoder (bert-base-uncased)...")
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        self.bert = BertModel.from_pretrained("bert-base-uncased").to(self.device).eval()

        logger.info("Loading HT-SAT audio feature extractor and backbone (laion/clap-htsat-unfused)...")
        self.audio_processor = ClapFeatureExtractor.from_pretrained("laion/clap-htsat-unfused")
        self.htsat = ClapAudioModel.from_pretrained("laion/clap-htsat-unfused").to(self.device).eval()
        self.target_sr = self.audio_processor.sampling_rate  # 48,000 Hz for CLAP HT-SAT

    @torch.no_grad()
    def extract_text_batch(self, captions: List[str]) -> np.ndarray:
        encoded = self.tokenizer(
            captions,
            padding="max_length",
            truncation=True,
            max_length=self.max_text_tokens,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.bert(**encoded)
        return outputs.last_hidden_state.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def extract_audio_batch(self, waveforms: List[np.ndarray]) -> np.ndarray:
        inputs = self.audio_processor(
            waveforms,
            sampling_rate=self.target_sr,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.htsat(**inputs)
        hidden = outputs.last_hidden_state
        if hidden.ndim == 4:
            temporal_seq = hidden.mean(dim=2)
        elif hidden.ndim == 3:
            temporal_seq = hidden.transpose(1, 2)
        else:
            raise ValueError(f"Unexpected HT-SAT hidden state shape: {hidden.shape}")

        temporal_seq = F.interpolate(
            temporal_seq,
            size=self.max_audio_frames,
            mode="linear",
            align_corners=False,
        )
        frame_embeddings = temporal_seq.transpose(1, 2).contiguous()
        return frame_embeddings.cpu().numpy().astype(np.float32)


def load_audiocaps_split(
    dataset_id: str,
    hf_split: str,
    target_count: int,
    target_sr: int,
    seed: int = 42,
) -> Tuple[List[np.ndarray], List[str], List[str]]:
    logger.info(f"Loading '{hf_split}' split from '{dataset_id}' (target={target_count} clips)...")
    ds = load_dataset(dataset_id, split=hf_split, streaming=True)

    cols = list(ds.features.keys()) if ds.features else list(next(iter(ds)).keys())
    audio_col = next((c for c in ["audio", "wav", "sound"] if c in cols), None)
    if audio_col is None:
        raise ValueError(
            f"Dataset '{dataset_id}' only contains metadata columns {cols} and has no audio waveforms. "
            "Use 'OpenSound/AudioCaps'."
        )

    # decode=False avoids torchcodec/FFmpeg completely; we decode raw bytes via soundfile
    ds = ds.cast_column(audio_col, Audio(decode=False))
    ds = ds.shuffle(seed=seed, buffer_size=500)

    waveforms, captions, clip_ids = [], [], []
    pbar = tqdm(total=target_count, desc=f"Collecting {hf_split}")

    for row in ds:
        if len(waveforms) >= target_count:
            break

        audio_obj = row.get(audio_col)
        caption = row.get("caption") or row.get("captions") or row.get("text") or row.get("sentence")
        if audio_obj is None or not caption:
            continue

        if isinstance(caption, list):
            caption = caption[0]

        try:
            if audio_obj.get("bytes") is not None:
                wav, orig_sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32")
            elif audio_obj.get("path"):
                wav, orig_sr = sf.read(audio_obj["path"], dtype="float32")
            else:
                continue

            if wav.ndim > 1:
                wav = np.mean(wav, axis=-1)

            if orig_sr != target_sr:
                wav = librosa.resample(wav, orig_sr=orig_sr, target_sr=target_sr)
        except Exception:
            continue

        if wav.size < int(0.5 * target_sr):
            continue

        max_samples = 10 * target_sr
        if wav.size > max_samples:
            wav = wav[:max_samples]

        waveforms.append(wav.astype(np.float32))
        captions.append(str(caption).strip())
        clip_ids.append(str(row.get("audiocap_id", row.get("youtube_id", row.get("id", len(clip_ids))))))
        pbar.update(1)

    pbar.close()
    if len(waveforms) < target_count:
        logger.warning(f"Only collected {len(waveforms)}/{target_count} valid clips for '{hf_split}'.")

    return waveforms, captions, clip_ids


def process_and_cache_split(
    extractor: DualFeatureExtractor,
    waveforms: List[np.ndarray],
    captions: List[str],
    clip_ids: List[str],
    out_dir: str,
    batch_size: int = 32,
):
    if len(waveforms) == 0:
        raise RuntimeError(f"Zero waveforms collected for '{out_dir}'. Aborting cache creation.")

    os.makedirs(out_dir, exist_ok=True)
    n_samples = len(waveforms)

    audio_mmap_path = os.path.join(out_dir, "audio_embeddings.npy")
    text_mmap_path = os.path.join(out_dir, "text_embeddings.npy")

    audio_mmap = np.lib.format.open_memmap(
        audio_mmap_path,
        mode="w+",
        dtype=np.float32,
        shape=(n_samples, extractor.max_audio_frames, 768),
    )
    text_mmap = np.lib.format.open_memmap(
        text_mmap_path,
        mode="w+",
        dtype=np.float32,
        shape=(n_samples, extractor.max_text_tokens, 768),
    )

    for start in tqdm(range(0, n_samples, batch_size), desc=f"Extracting -> {out_dir}"):
        end = min(start + batch_size, n_samples)
        audio_mmap[start:end] = extractor.extract_audio_batch(waveforms[start:end])
        text_mmap[start:end] = extractor.extract_text_batch(captions[start:end])

    audio_mmap.flush()
    text_mmap.flush()

    manifest = [
        {"index": i, "clip_id": clip_ids[i], "caption": captions[i]}
        for i in range(n_samples)
    ]
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info(
        f"Saved {n_samples} items to '{out_dir}': "
        f"audio={audio_mmap.shape}, text={text_mmap.shape}"
    )


def main():
    parser = argparse.ArgumentParser(description="Extract and cache HT-SAT + BERT embeddings for AudioCaps.")
    parser.add_argument("--dataset_id", type=str, default="OpenSound/AudioCaps", help="Hugging Face AudioCaps dataset ID with audio files.")
    parser.add_argument("--output_dir", type=str, default="./data/audiocaps_cached", help="Output cache directory.")
    parser.add_argument("--train_size", type=int, default=8000, help="Number of training clips (proposal: 8000).")
    parser.add_argument("--val_size", type=int, default=1000, help="Number of validation clips (proposal: 1000).")
    parser.add_argument("--test_size", type=int, default=1000, help="Number of test clips (proposal: 1000).")
    parser.add_argument("--max_audio_frames", type=int, default=64, help="Fixed temporal frame sequence length.")
    parser.add_argument("--max_text_tokens", type=int, default=30, help="Max BERT tokens (paper: 30).")
    parser.add_argument("--batch_size", type=int, default=32, help="Extraction batch size.")
    parser.add_argument("--device", type=str, default="cpu", help="Device for extraction ('cpu' or 'cuda').")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for subset sampling.")
    args = parser.parse_args()

    extractor = DualFeatureExtractor(
        max_audio_frames=args.max_audio_frames,
        max_text_tokens=args.max_text_tokens,
        device=args.device,
    )

    splits = [
        ("train", "train", args.train_size),
        ("validation", "val", args.val_size),
        ("test", "test", args.test_size),
    ]

    for hf_split, local_name, count in splits:
        if count <= 0:
            continue
        waveforms, captions, clip_ids = load_audiocaps_split(
            dataset_id=args.dataset_id,
            hf_split=hf_split,
            target_count=count,
            target_sr=extractor.target_sr,
            seed=args.seed,
        )
        process_and_cache_split(
            extractor=extractor,
            waveforms=waveforms,
            captions=captions,
            clip_ids=clip_ids,
            out_dir=os.path.join(args.output_dir, local_name),
            batch_size=args.batch_size,
        )

    logger.info("AudioCaps feature extraction and caching complete.")


if __name__ == "__main__":
    main()