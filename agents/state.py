from enum import Enum
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field
from datetime import datetime
import json
import os


class AgentStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    ERROR = "error"


class DataConfig(BaseModel):
    sample_rate: int = 16000
    n_mels: int = 128
    n_fft: int = 2048
    hop_length: int = 512
    max_duration: float = 5.0
    train_split: float = 0.7
    val_split: float = 0.15
    test_split: float = 0.15
    augmentation_enabled: bool = True
    noise_factor: float = 0.005


class ModelConfig(BaseModel):
    num_classes: int = 10
    hidden_channels: List[int] = Field(default_factory=lambda: [32, 64, 128])
    dropout_rate: float = 0.3
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4


class TrainingConfig(BaseModel):
    max_epochs: int = 50
    batch_size: int = 32
    early_stopping_patience: int = 5
    checkpoint_dir: str = "checkpoints"
    log_every_n_steps: int = 10
    accelerator: str = "auto"


class AgentState(BaseModel):
    status: AgentStatus = AgentStatus.IDLE
    progress: float = 0.0
    message: str = ""
    last_updated: datetime = Field(default_factory=datetime.now)
    error: Optional[str] = None


class MetricsLog(BaseModel):
    epoch: int
    train_loss: float
    val_loss: Optional[float] = None
    train_accuracy: Optional[float] = None
    val_accuracy: Optional[float] = None
    timestamp: datetime = Field(default_factory=datetime.now)


class PipelineState(BaseModel):
    data_config: DataConfig = Field(default_factory=DataConfig)
    ml_model_config: ModelConfig = Field(default_factory=ModelConfig)
    training_config: TrainingConfig = Field(default_factory=TrainingConfig)
    
    data_agent: AgentState = Field(default_factory=AgentState)
    model_agent: AgentState = Field(default_factory=AgentState)
    training_agent: AgentState = Field(default_factory=AgentState)
    evaluation_agent: AgentState = Field(default_factory=AgentState)
    
    audio_files: List[str] = Field(default_factory=list)
    class_labels: Dict[str, int] = Field(default_factory=dict)
    num_samples: int = 0
    
    metrics_history: List[MetricsLog] = Field(default_factory=list)
    best_val_accuracy: float = 0.0
    best_epoch: int = 0
    
    model_path: Optional[str] = None
    export_path: Optional[str] = None
    
    confusion_matrix: Optional[List[List[int]]] = None
    classification_report: Optional[Dict[str, Any]] = None
    
    def update_agent_status(self, agent: str, status: AgentStatus, 
                           message: str = "", progress: float = None,
                           error: str = None):
        agent_state = getattr(self, f"{agent}_agent")
        agent_state.status = status
        agent_state.message = message
        agent_state.last_updated = datetime.now()
        if progress is not None:
            agent_state.progress = progress
        if error is not None:
            agent_state.error = error
    
    def add_metrics(self, epoch: int, train_loss: float, 
                   val_loss: float = None, train_accuracy: float = None,
                   val_accuracy: float = None):
        metrics = MetricsLog(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            train_accuracy=train_accuracy,
            val_accuracy=val_accuracy
        )
        self.metrics_history.append(metrics)
        
        if val_accuracy is not None and val_accuracy > self.best_val_accuracy:
            self.best_val_accuracy = val_accuracy
            self.best_epoch = epoch
    
    def save_state(self, path: str = "pipeline_state.json"):
        with open(path, 'w') as f:
            json.dump(self.model_dump(mode='json'), f, default=str, indent=2)
    
    @classmethod
    def load_state(cls, path: str = "pipeline_state.json") -> "PipelineState":
        if os.path.exists(path):
            with open(path, 'r') as f:
                data = json.load(f)
            return cls(**data)
        return cls()
