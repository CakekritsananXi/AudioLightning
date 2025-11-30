import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    EarlyStopping, 
    ModelCheckpoint, 
    RichProgressBar,
    LearningRateMonitor
)
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any, Callable
import os
from datetime import datetime
from .state import PipelineState, AgentStatus
from .model_agent import AudioClassifierLightning


class MetricsCallback(pl.Callback):
    def __init__(self, state: PipelineState, 
                 progress_callback: Callable[[int, int, Dict], None] = None):
        super().__init__()
        self.state = state
        self.progress_callback = progress_callback
        
    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        metrics = trainer.callback_metrics
        
        train_loss = float(metrics.get('train_loss_epoch', metrics.get('train_loss', 0)))
        val_loss = float(metrics.get('val_loss', 0))
        train_acc = float(metrics.get('train_acc', 0))
        val_acc = float(metrics.get('val_acc', 0))
        
        self.state.add_metrics(
            epoch=trainer.current_epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            train_accuracy=train_acc,
            val_accuracy=val_acc
        )
        
        progress = (trainer.current_epoch + 1) / trainer.max_epochs
        self.state.update_agent_status(
            "training", 
            AgentStatus.RUNNING,
            f"Epoch {trainer.current_epoch + 1}/{trainer.max_epochs} - "
            f"Loss: {train_loss:.4f}, Val Acc: {val_acc:.2%}",
            progress=progress
        )
        
        if self.progress_callback:
            self.progress_callback(trainer.current_epoch, trainer.max_epochs, {
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_acc': train_acc,
                'val_acc': val_acc
            })


class TrainingAgent:
    def __init__(self, state: PipelineState):
        self.state = state
        self.trainer: Optional[pl.Trainer] = None
        self.progress_callback: Optional[Callable] = None
        
    def set_progress_callback(self, callback: Callable[[int, int, Dict], None]):
        self.progress_callback = callback
    
    def configure_trainer(self) -> pl.Trainer:
        self.state.update_agent_status("training", AgentStatus.RUNNING,
                                       "Configuring trainer...")
        
        config = self.state.training_config
        
        checkpoint_dir = config.checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=config.early_stopping_patience,
                mode='min',
                verbose=True
            ),
            ModelCheckpoint(
                dirpath=checkpoint_dir,
                filename='best-{epoch:02d}-{val_acc:.4f}',
                monitor='val_acc',
                mode='max',
                save_top_k=3,
                save_last=True,
                verbose=True
            ),
            MetricsCallback(self.state, self.progress_callback),
            LearningRateMonitor(logging_interval='epoch')
        ]
        
        accelerator = config.accelerator
        if accelerator == "auto":
            accelerator = "gpu" if torch.cuda.is_available() else "cpu"
        
        self.trainer = pl.Trainer(
            max_epochs=config.max_epochs,
            accelerator=accelerator,
            devices=1,
            callbacks=callbacks,
            log_every_n_steps=config.log_every_n_steps,
            enable_progress_bar=True,
            enable_model_summary=True,
            deterministic=True
        )
        
        self.state.update_agent_status("training", AgentStatus.IDLE,
                                       f"Trainer configured: {accelerator} accelerator. Ready to train.",
                                       progress=0.0)
        
        return self.trainer
    
    def train(self, model: AudioClassifierLightning,
             train_loader: DataLoader,
             val_loader: DataLoader) -> Dict[str, Any]:
        
        if self.trainer is None:
            self.configure_trainer()
        
        self.state.update_agent_status("training", AgentStatus.RUNNING,
                                       "Starting training...", progress=0.0)
        self.state.metrics_history = []
        self.state.best_val_accuracy = 0.0
        self.state.best_epoch = 0
        
        try:
            self.trainer.fit(model, train_loader, val_loader)
            
            best_model_path = self.trainer.checkpoint_callback.best_model_path
            if best_model_path:
                self.state.model_path = best_model_path
            
            final_metrics = {
                'final_train_loss': model.train_loss_history[-1] if model.train_loss_history else 0,
                'final_val_loss': model.val_loss_history[-1] if model.val_loss_history else 0,
                'final_train_acc': model.train_acc_history[-1] if model.train_acc_history else 0,
                'final_val_acc': model.val_acc_history[-1] if model.val_acc_history else 0,
                'best_val_acc': self.state.best_val_accuracy,
                'best_epoch': self.state.best_epoch,
                'total_epochs': self.trainer.current_epoch + 1,
                'best_model_path': best_model_path
            }
            
            self.state.update_agent_status("training", AgentStatus.COMPLETED,
                                          f"Training complete! Best val acc: {self.state.best_val_accuracy:.2%}",
                                          progress=1.0)
            
            return final_metrics
            
        except Exception as e:
            self.state.update_agent_status("training", AgentStatus.ERROR,
                                          error=str(e))
            return {'error': str(e)}
    
    def resume_training(self, model: AudioClassifierLightning,
                       train_loader: DataLoader,
                       val_loader: DataLoader,
                       checkpoint_path: str) -> Dict[str, Any]:
        if not os.path.exists(checkpoint_path):
            self.state.update_agent_status("training", AgentStatus.ERROR,
                                          error=f"Checkpoint not found: {checkpoint_path}")
            return {'error': 'Checkpoint not found'}
        
        if self.trainer is None:
            self.configure_trainer()
        
        self.state.update_agent_status("training", AgentStatus.RUNNING,
                                       "Resuming training from checkpoint...")
        
        try:
            self.trainer.fit(model, train_loader, val_loader, ckpt_path=checkpoint_path)
            
            final_metrics = {
                'final_train_loss': model.train_loss_history[-1] if model.train_loss_history else 0,
                'final_val_loss': model.val_loss_history[-1] if model.val_loss_history else 0,
                'final_train_acc': model.train_acc_history[-1] if model.train_acc_history else 0,
                'final_val_acc': model.val_acc_history[-1] if model.val_acc_history else 0,
                'best_val_acc': self.state.best_val_accuracy,
                'resumed_from': checkpoint_path
            }
            
            self.state.update_agent_status("training", AgentStatus.COMPLETED,
                                          "Training resumed and completed!",
                                          progress=1.0)
            
            return final_metrics
            
        except Exception as e:
            self.state.update_agent_status("training", AgentStatus.ERROR,
                                          error=str(e))
            return {'error': str(e)}
    
    def test(self, model: AudioClassifierLightning,
            test_loader: DataLoader) -> Dict[str, Any]:
        if self.trainer is None:
            self.configure_trainer()
        
        self.state.update_agent_status("training", AgentStatus.RUNNING,
                                       "Running test evaluation...")
        
        try:
            results = self.trainer.test(model, test_loader)
            
            self.state.update_agent_status("training", AgentStatus.COMPLETED,
                                          f"Test complete! Accuracy: {results[0].get('test_acc', 0):.2%}",
                                          progress=1.0)
            
            return results[0] if results else {}
            
        except Exception as e:
            self.state.update_agent_status("training", AgentStatus.ERROR,
                                          error=str(e))
            return {'error': str(e)}
    
    def get_training_history(self) -> Dict[str, list]:
        return {
            'epochs': list(range(1, len(self.state.metrics_history) + 1)),
            'train_loss': [m.train_loss for m in self.state.metrics_history],
            'val_loss': [m.val_loss for m in self.state.metrics_history],
            'train_accuracy': [m.train_accuracy for m in self.state.metrics_history],
            'val_accuracy': [m.val_accuracy for m in self.state.metrics_history]
        }
