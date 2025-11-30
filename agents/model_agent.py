import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from typing import Optional, Dict, Any, Tuple
import os
from .state import PipelineState, AgentStatus, ModelConfig


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class AudioClassifierCNN(nn.Module):
    def __init__(self, config: ModelConfig, input_shape: Tuple[int, int] = (128, 157)):
        super().__init__()
        self.config = config
        
        channels = [1] + config.hidden_channels
        self.conv_blocks = nn.ModuleList([
            ConvBlock(channels[i], channels[i+1], config.dropout_rate)
            for i in range(len(channels) - 1)
        ])
        
        h, w = input_shape
        for _ in range(len(config.hidden_channels)):
            h = h // 2
            w = w // 2
        
        self.flatten_size = config.hidden_channels[-1] * h * w
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flatten_size, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout_rate),
            nn.Linear(128, config.num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        return self.classifier(x)


class AudioClassifierLightning(pl.LightningModule):
    def __init__(self, config: ModelConfig, input_shape: Tuple[int, int] = (128, 157)):
        super().__init__()
        self.save_hyperparameters()
        self.config = config
        
        self.model = AudioClassifierCNN(config, input_shape)
        
        self.train_loss_history = []
        self.val_loss_history = []
        self.train_acc_history = []
        self.val_acc_history = []
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
    
    def _compute_metrics(self, logits: torch.Tensor, targets: torch.Tensor) -> Dict[str, torch.Tensor]:
        loss = F.cross_entropy(logits, targets)
        preds = torch.argmax(logits, dim=1)
        acc = (preds == targets).float().mean()
        return {'loss': loss, 'acc': acc}
    
    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        x, y = batch
        logits = self(x)
        metrics = self._compute_metrics(logits, y)
        
        self.log('train_loss', metrics['loss'], prog_bar=True, on_step=True, on_epoch=True)
        self.log('train_acc', metrics['acc'], prog_bar=True, on_step=False, on_epoch=True)
        
        return metrics['loss']
    
    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        x, y = batch
        logits = self(x)
        metrics = self._compute_metrics(logits, y)
        
        self.log('val_loss', metrics['loss'], prog_bar=True, on_epoch=True)
        self.log('val_acc', metrics['acc'], prog_bar=True, on_epoch=True)
        
        return metrics['loss']
    
    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        x, y = batch
        logits = self(x)
        metrics = self._compute_metrics(logits, y)
        
        self.log('test_loss', metrics['loss'], on_epoch=True)
        self.log('test_acc', metrics['acc'], on_epoch=True)
        
        return metrics['loss']
    
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=3,
            verbose=True
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss',
                'frequency': 1
            }
        }
    
    def on_train_epoch_end(self):
        train_loss = self.trainer.callback_metrics.get('train_loss_epoch', 0)
        train_acc = self.trainer.callback_metrics.get('train_acc', 0)
        self.train_loss_history.append(float(train_loss))
        self.train_acc_history.append(float(train_acc))
    
    def on_validation_epoch_end(self):
        val_loss = self.trainer.callback_metrics.get('val_loss', 0)
        val_acc = self.trainer.callback_metrics.get('val_acc', 0)
        self.val_loss_history.append(float(val_loss))
        self.val_acc_history.append(float(val_acc))


class ModelAgent:
    def __init__(self, state: PipelineState):
        self.state = state
        self.model: Optional[AudioClassifierLightning] = None
        
    def build_model(self, input_shape: Tuple[int, int] = None) -> AudioClassifierLightning:
        self.state.update_agent_status("model", AgentStatus.RUNNING,
                                       "Building model architecture...")
        
        if input_shape is None:
            config = self.state.data_config
            n_frames = int(config.max_duration * config.sample_rate / config.hop_length) + 1
            input_shape = (config.n_mels, n_frames)
        
        self.model = AudioClassifierLightning(
            self.state.ml_model_config,
            input_shape
        )
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        self.state.update_agent_status("model", AgentStatus.COMPLETED,
                                       f"Model built: {trainable_params:,} trainable parameters",
                                       progress=1.0)
        
        return self.model
    
    def get_model_summary(self) -> Dict[str, Any]:
        if self.model is None:
            return {}
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'num_classes': self.state.ml_model_config.num_classes,
            'hidden_channels': self.state.ml_model_config.hidden_channels,
            'dropout_rate': self.state.ml_model_config.dropout_rate,
            'learning_rate': self.state.ml_model_config.learning_rate
        }
    
    def save_checkpoint(self, path: str = None) -> str:
        if self.model is None:
            self.state.update_agent_status("model", AgentStatus.ERROR,
                                          error="No model to save")
            return None
        
        if path is None:
            os.makedirs(self.state.training_config.checkpoint_dir, exist_ok=True)
            path = os.path.join(self.state.training_config.checkpoint_dir, 
                               "model_checkpoint.ckpt")
        
        self.state.update_agent_status("model", AgentStatus.RUNNING,
                                       "Saving checkpoint...")
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.state.ml_model_config.model_dump(),
            'train_loss_history': self.model.train_loss_history,
            'val_loss_history': self.model.val_loss_history,
            'train_acc_history': self.model.train_acc_history,
            'val_acc_history': self.model.val_acc_history
        }, path)
        
        self.state.model_path = path
        self.state.update_agent_status("model", AgentStatus.COMPLETED,
                                       f"Checkpoint saved: {path}",
                                       progress=1.0)
        
        return path
    
    def load_checkpoint(self, path: str) -> bool:
        if not os.path.exists(path):
            self.state.update_agent_status("model", AgentStatus.ERROR,
                                          error=f"Checkpoint not found: {path}")
            return False
        
        self.state.update_agent_status("model", AgentStatus.RUNNING,
                                       "Loading checkpoint...")
        
        checkpoint = torch.load(path, map_location='cpu')
        
        config = ModelConfig(**checkpoint['config'])
        self.state.ml_model_config = config
        
        self.build_model()
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.train_loss_history = checkpoint.get('train_loss_history', [])
        self.model.val_loss_history = checkpoint.get('val_loss_history', [])
        self.model.train_acc_history = checkpoint.get('train_acc_history', [])
        self.model.val_acc_history = checkpoint.get('val_acc_history', [])
        
        self.state.model_path = path
        self.state.update_agent_status("model", AgentStatus.COMPLETED,
                                       f"Checkpoint loaded: {path}",
                                       progress=1.0)
        
        return True
    
    def export_torchscript(self, path: str = None) -> str:
        if self.model is None:
            self.state.update_agent_status("model", AgentStatus.ERROR,
                                          error="No model to export")
            return None
        
        if path is None:
            os.makedirs(self.state.training_config.checkpoint_dir, exist_ok=True)
            path = os.path.join(self.state.training_config.checkpoint_dir,
                               "model_scripted.pt")
        
        self.state.update_agent_status("model", AgentStatus.RUNNING,
                                       "Exporting to TorchScript...")
        
        self.model.eval()
        
        config = self.state.data_config
        n_frames = int(config.max_duration * config.sample_rate / config.hop_length) + 1
        example_input = torch.randn(1, 1, config.n_mels, n_frames)
        
        scripted_model = torch.jit.trace(self.model.model, example_input)
        scripted_model.save(path)
        
        self.state.export_path = path
        self.state.update_agent_status("model", AgentStatus.COMPLETED,
                                       f"TorchScript exported: {path}",
                                       progress=1.0)
        
        return path
    
    def export_onnx(self, path: str = None) -> str:
        if self.model is None:
            self.state.update_agent_status("model", AgentStatus.ERROR,
                                          error="No model to export")
            return None
        
        if path is None:
            os.makedirs(self.state.training_config.checkpoint_dir, exist_ok=True)
            path = os.path.join(self.state.training_config.checkpoint_dir,
                               "model.onnx")
        
        self.state.update_agent_status("model", AgentStatus.RUNNING,
                                       "Exporting to ONNX...")
        
        self.model.eval()
        
        config = self.state.data_config
        n_frames = int(config.max_duration * config.sample_rate / config.hop_length) + 1
        example_input = torch.randn(1, 1, config.n_mels, n_frames)
        
        torch.onnx.export(
            self.model.model,
            example_input,
            path,
            input_names=['audio_spectrogram'],
            output_names=['class_logits'],
            dynamic_axes={
                'audio_spectrogram': {0: 'batch_size'},
                'class_logits': {0: 'batch_size'}
            },
            opset_version=11
        )
        
        self.state.export_path = path
        self.state.update_agent_status("model", AgentStatus.COMPLETED,
                                       f"ONNX exported: {path}",
                                       progress=1.0)
        
        return path
