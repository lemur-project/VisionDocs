import torch
import librosa
import numpy as np
import torchaudio

NUM_CHANNELS = 1
NUM_FREQ_BINS = 195

class BatchModalityCollator:
    def __init__(self, processor, modality):
        self.processor = processor
        self.modality = modality
        
    def prepare_audio_inputs(self, sample):
        waveform, sr = sample
        waveform = resample_audio(waveform, sr, 24000)
        return self.processor(waveform.squeeze(0).cpu().numpy(), sampling_rate=24000, return_tensors="pt")
    
    def prepare_image_inputs(self, sample):
        return self.processor(sample, return_tensors="pt")

    def prepare_score_inputs(self, sample):
        return self.processor(sample, return_tensors="pt", truncation=True, padding=True)
    
    def __call__(self, batch):
        samples, labels = zip(*batch)
        inputs = [getattr(self, f"prepare_{self.modality}_inputs")(sample) for sample in samples]
        return inputs, labels

def get_spectrogram_from_file(path: str) -> np.ndarray:
    y, fs = librosa.load(path, sr=22050)
    stft_fmax = 2093
    stft_frequency_filter_max = librosa.fft_frequencies(sr=fs, n_fft=4096) <= stft_fmax

    stft = librosa.stft(y, hop_length=256, win_length=2048, window="hann", n_fft=4096)
    stft = stft[stft_frequency_filter_max]

    stft_db = librosa.amplitude_to_db(np.abs(np.array(stft)), ref=np.max)
    log_stft = ((1.0 / 80.0) * stft_db) + 1.0

    return log_stft


def preprocess_audio(path: str) -> torch.Tensor:
    # Get spectrogram (already normalized)
    x = get_spectrogram_from_file(path)
    # Convert to PyTorch tensor
    x = np.expand_dims(x, 0)
    x = torch.from_numpy(x)  # [1, freq_bins, time_frames]
    return x

def resample_audio(waveform, sr, target_sr):
    """
    Resample the audio waveform to the target sampling rate.
    """
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)
    return waveform