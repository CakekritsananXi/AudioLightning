import os
import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional, Dict, Any
import librosa
from sklearn.model_selection import train_test_split
from .state import PipelineState, AgentStatus, DataConfig


class AudioDataset(Dataset):
    def __init__(self, audio_paths: List[str], labels: List[int],
                 config: DataConfig, augment: bool = False):
        self.audio_paths = audio_paths
        self.labels = labels
        self.config = config
        self.augment = augment
        
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=config.sample_rate,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            n_mels=config.n_mels
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()
        
    def __len__(self) -> int:
        return len(self.audio_paths)
    
    def _load_audio(self, path: str) -> torch.Tensor:
        try:
            waveform, sr = torchaudio.load(path)
        except Exception:
            waveform, sr = librosa.load(path, sr=self.config.sample_rate, mono=True)
            waveform = torch.tensor(waveform).unsqueeze(0)
        
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        if sr != self.config.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.config.sample_rate)
            waveform = resampler(waveform)
        
        max_samples = int(self.config.max_duration * self.config.sample_rate)
        if waveform.shape[1] > max_samples:
            waveform = waveform[:, :max_samples]
        elif waveform.shape[1] < max_samples:
            padding = max_samples - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, padding))
        
        return waveform
    
    def _augment(self, waveform: torch.Tensor) -> torch.Tensor:
        if not self.augment or not self.config.augmentation_enabled:
            return waveform
        
        if np.random.random() < 0.5:
            noise = torch.randn_like(waveform) * self.config.noise_factor
            waveform = waveform + noise
        
        if np.random.random() < 0.3:
            shift = np.random.randint(0, waveform.shape[1] // 10)
            waveform = torch.roll(waveform, shift, dims=1)
        
        return waveform
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        audio_path = self.audio_paths[idx]
        label = self.labels[idx]
        
        waveform = self._load_audio(audio_path)
        waveform = self._augment(waveform)
        
        mel_spec = self.mel_transform(waveform)
        mel_spec_db = self.amplitude_to_db(mel_spec)
        
        return mel_spec_db, label


class DataAgent:
    def __init__(self, state: PipelineState):
        self.state = state
        self.train_dataset: Optional[AudioDataset] = None
        self.val_dataset: Optional[AudioDataset] = None
        self.test_dataset: Optional[AudioDataset] = None
        
    def scan_audio_files(self, directory: str) -> Dict[str, List[str]]:
        self.state.update_agent_status("data", AgentStatus.RUNNING, 
                                       "Scanning audio files...")
        
        class_files = {}
        supported_formats = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
        
        if not os.path.exists(directory):
            self.state.update_agent_status("data", AgentStatus.ERROR,
                                          error=f"Directory not found: {directory}")
            return {}
        
        for root, dirs, files in os.walk(directory):
            class_name = os.path.basename(root)
            for file in files:
                if os.path.splitext(file)[1].lower() in supported_formats:
                    if class_name not in class_files:
                        class_files[class_name] = []
                    class_files[class_name].append(os.path.join(root, file))
        
        self.state.class_labels = {name: idx for idx, name in enumerate(sorted(class_files.keys()))}
        self.state.audio_files = sum(class_files.values(), [])
        self.state.num_samples = len(self.state.audio_files)
        self.state.ml_model_config.num_classes = len(class_files)
        
        return class_files
    
    def prepare_datasets(self, audio_paths: List[str] = None, 
                        labels: List[int] = None,
                        class_files: Dict[str, List[str]] = None) -> Tuple[DataLoader, DataLoader, DataLoader]:
        self.state.update_agent_status("data", AgentStatus.RUNNING,
                                       "Preparing datasets...", progress=0.2)
        
        if class_files is not None:
            audio_paths = []
            labels = []
            for class_name, files in class_files.items():
                audio_paths.extend(files)
                labels.extend([self.state.class_labels[class_name]] * len(files))
        
        if audio_paths is None or labels is None:
            self.state.update_agent_status("data", AgentStatus.ERROR,
                                          error="No audio data provided")
            return None, None, None
        
        audio_paths = np.array(audio_paths)
        labels = np.array(labels)
        
        config = self.state.data_config
        
        train_paths, temp_paths, train_labels, temp_labels = train_test_split(
            audio_paths, labels,
            train_size=config.train_split,
            stratify=labels,
            random_state=42
        )
        
        val_ratio = config.val_split / (config.val_split + config.test_split)
        val_paths, test_paths, val_labels, test_labels = train_test_split(
            temp_paths, temp_labels,
            train_size=val_ratio,
            stratify=temp_labels,
            random_state=42
        )
        
        self.state.update_agent_status("data", AgentStatus.RUNNING,
                                       "Creating data loaders...", progress=0.5)
        
        self.train_dataset = AudioDataset(
            list(train_paths), list(train_labels), config, augment=True
        )
        self.val_dataset = AudioDataset(
            list(val_paths), list(val_labels), config, augment=False
        )
        self.test_dataset = AudioDataset(
            list(test_paths), list(test_labels), config, augment=False
        )
        
        batch_size = self.state.training_config.batch_size
        
        train_loader = DataLoader(
            self.train_dataset, 
            batch_size=batch_size, 
            shuffle=True,
            num_workers=0,
            pin_memory=False
        )
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False
        )
        test_loader = DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False
        )
        
        self.state.update_agent_status("data", AgentStatus.COMPLETED,
                                       f"Datasets ready: {len(self.train_dataset)} train, "
                                       f"{len(self.val_dataset)} val, {len(self.test_dataset)} test",
                                       progress=1.0)
        
        return train_loader, val_loader, test_loader
    
    def get_sample_spectrogram(self, audio_path: str) -> Tuple[np.ndarray, np.ndarray]:
        config = self.state.data_config
        
        try:
            waveform, sr = librosa.load(audio_path, sr=config.sample_rate, mono=True)
        except Exception as e:
            return None, None
        
        max_samples = int(config.max_duration * config.sample_rate)
        if len(waveform) > max_samples:
            waveform = waveform[:max_samples]
        elif len(waveform) < max_samples:
            waveform = np.pad(waveform, (0, max_samples - len(waveform)))
        
        mel_spec = librosa.feature.melspectrogram(
            y=waveform,
            sr=config.sample_rate,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            n_mels=config.n_mels
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        return waveform, mel_spec_db
    
    def generate_synthetic_data(self, num_classes: int = 5, 
                               samples_per_class: int = 20,
                               output_dir: str = "sample_audio") -> Dict[str, List[str]]:
        self.state.update_agent_status("data", AgentStatus.RUNNING,
                                       "Generating synthetic audio data...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        class_files = {}
        class_names = [f"class_{i}" for i in range(num_classes)]
        
        for i, class_name in enumerate(class_names):
            class_dir = os.path.join(output_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
            class_files[class_name] = []
            
            base_freq = 200 + i * 100
            
            for j in range(samples_per_class):
                duration = 2.0
                sr = self.state.data_config.sample_rate
                t = np.linspace(0, duration, int(sr * duration))
                
                freq = base_freq + np.random.uniform(-20, 20)
                amplitude = 0.5 + np.random.uniform(-0.1, 0.1)
                
                signal = amplitude * np.sin(2 * np.pi * freq * t)
                
                harmonics = [2, 3, 4]
                for h in harmonics:
                    if np.random.random() > 0.5:
                        signal += (amplitude / h) * np.sin(2 * np.pi * freq * h * t)
                
                noise = np.random.normal(0, 0.02, len(signal))
                signal += noise
                
                signal = signal / np.max(np.abs(signal)) * 0.8
                signal = signal.astype(np.float32)
                
                file_path = os.path.join(class_dir, f"sample_{j:03d}.wav")
                
                import soundfile as sf
                sf.write(file_path, signal, sr)
                
                class_files[class_name].append(file_path)
            
            self.state.update_agent_status("data", AgentStatus.RUNNING,
                                          f"Generated class {i+1}/{num_classes}",
                                          progress=(i+1)/num_classes * 0.8)
        
        self.state.class_labels = {name: idx for idx, name in enumerate(class_names)}
        self.state.audio_files = sum(class_files.values(), [])
        self.state.num_samples = len(self.state.audio_files)
        self.state.ml_model_config.num_classes = num_classes
        
        self.state.update_agent_status("data", AgentStatus.COMPLETED,
                                       f"Generated {num_classes * samples_per_class} samples",
                                       progress=1.0)
        
        return class_files
