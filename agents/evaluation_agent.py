import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from typing import Optional, Dict, Any, List, Tuple
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from .state import PipelineState, AgentStatus
from .model_agent import AudioClassifierLightning


class EvaluationAgent:
    def __init__(self, state: PipelineState):
        self.state = state
        self.predictions: Optional[np.ndarray] = None
        self.true_labels: Optional[np.ndarray] = None
        self.probabilities: Optional[np.ndarray] = None
        
    def evaluate(self, model: AudioClassifierLightning,
                data_loader: DataLoader) -> Dict[str, Any]:
        self.state.update_agent_status("evaluation", AgentStatus.RUNNING,
                                       "Running model evaluation...")
        
        model.eval()
        device = next(model.parameters()).device
        
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch_idx, (x, y) in enumerate(data_loader):
                x = x.to(device)
                logits = model(x)
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(probs, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.numpy())
                all_probs.extend(probs.cpu().numpy())
                
                progress = (batch_idx + 1) / len(data_loader) * 0.5
                self.state.update_agent_status("evaluation", AgentStatus.RUNNING,
                                              f"Processing batch {batch_idx + 1}/{len(data_loader)}",
                                              progress=progress)
        
        self.predictions = np.array(all_preds)
        self.true_labels = np.array(all_labels)
        self.probabilities = np.array(all_probs)
        
        self.state.update_agent_status("evaluation", AgentStatus.RUNNING,
                                       "Computing metrics...", progress=0.6)
        
        metrics = self._compute_metrics()
        
        self.state.update_agent_status("evaluation", AgentStatus.RUNNING,
                                       "Generating confusion matrix...", progress=0.8)
        
        cm = confusion_matrix(self.true_labels, self.predictions)
        self.state.confusion_matrix = cm.tolist()
        
        class_names = list(self.state.class_labels.keys())
        report = classification_report(
            self.true_labels, 
            self.predictions,
            target_names=class_names,
            output_dict=True
        )
        self.state.classification_report = report
        
        self.state.update_agent_status("evaluation", AgentStatus.COMPLETED,
                                       f"Evaluation complete! Accuracy: {metrics['accuracy']:.2%}",
                                       progress=1.0)
        
        return metrics
    
    def _compute_metrics(self) -> Dict[str, float]:
        accuracy = accuracy_score(self.true_labels, self.predictions)
        precision = precision_score(self.true_labels, self.predictions, average='weighted')
        recall = recall_score(self.true_labels, self.predictions, average='weighted')
        f1 = f1_score(self.true_labels, self.predictions, average='weighted')
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
    
    def plot_confusion_matrix(self) -> go.Figure:
        if self.state.confusion_matrix is None:
            return None
        
        cm = np.array(self.state.confusion_matrix)
        class_names = list(self.state.class_labels.keys())
        
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_normalized = np.nan_to_num(cm_normalized)
        
        text_annotations = [[f"{cm[i][j]}<br>({cm_normalized[i][j]:.1%})" 
                            for j in range(len(class_names))]
                           for i in range(len(class_names))]
        
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=class_names,
            y=class_names,
            text=text_annotations,
            texttemplate="%{text}",
            textfont={"size": 12},
            colorscale='Blues',
            showscale=True
        ))
        
        fig.update_layout(
            title='Confusion Matrix',
            xaxis_title='Predicted Label',
            yaxis_title='True Label',
            xaxis={'side': 'bottom'},
            yaxis={'autorange': 'reversed'},
            width=600,
            height=500
        )
        
        return fig
    
    def plot_training_curves(self) -> go.Figure:
        history = {
            'epochs': list(range(1, len(self.state.metrics_history) + 1)),
            'train_loss': [m.train_loss for m in self.state.metrics_history],
            'val_loss': [m.val_loss for m in self.state.metrics_history],
            'train_accuracy': [m.train_accuracy for m in self.state.metrics_history],
            'val_accuracy': [m.val_accuracy for m in self.state.metrics_history]
        }
        
        if not history['epochs']:
            return None
        
        from plotly.subplots import make_subplots
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Loss Curves', 'Accuracy Curves')
        )
        
        fig.add_trace(
            go.Scatter(x=history['epochs'], y=history['train_loss'],
                      mode='lines+markers', name='Train Loss',
                      line=dict(color='#FF6B35')),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=history['epochs'], y=history['val_loss'],
                      mode='lines+markers', name='Val Loss',
                      line=dict(color='#4A90E2')),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=history['epochs'], y=history['train_accuracy'],
                      mode='lines+markers', name='Train Accuracy',
                      line=dict(color='#FF6B35')),
            row=1, col=2
        )
        fig.add_trace(
            go.Scatter(x=history['epochs'], y=history['val_accuracy'],
                      mode='lines+markers', name='Val Accuracy',
                      line=dict(color='#4A90E2')),
            row=1, col=2
        )
        
        fig.update_layout(
            title='Training Progress',
            height=400,
            showlegend=True
        )
        
        fig.update_xaxes(title_text='Epoch', row=1, col=1)
        fig.update_xaxes(title_text='Epoch', row=1, col=2)
        fig.update_yaxes(title_text='Loss', row=1, col=1)
        fig.update_yaxes(title_text='Accuracy', row=1, col=2)
        
        return fig
    
    def plot_class_performance(self) -> go.Figure:
        if self.state.classification_report is None:
            return None
        
        report = self.state.classification_report
        class_names = list(self.state.class_labels.keys())
        
        metrics = ['precision', 'recall', 'f1-score']
        data = []
        
        for metric in metrics:
            values = [report.get(cls, {}).get(metric, 0) for cls in class_names]
            data.append(go.Bar(name=metric.capitalize(), x=class_names, y=values))
        
        fig = go.Figure(data=data)
        
        fig.update_layout(
            barmode='group',
            title='Per-Class Performance Metrics',
            xaxis_title='Class',
            yaxis_title='Score',
            yaxis=dict(range=[0, 1]),
            height=400
        )
        
        return fig
    
    def plot_prediction_confidence(self) -> go.Figure:
        if self.probabilities is None:
            return None
        
        max_probs = np.max(self.probabilities, axis=1)
        
        correct_mask = self.predictions == self.true_labels
        correct_probs = max_probs[correct_mask]
        incorrect_probs = max_probs[~correct_mask]
        
        fig = go.Figure()
        
        if len(correct_probs) > 0:
            fig.add_trace(go.Histogram(
                x=correct_probs,
                name='Correct Predictions',
                marker_color='#28A745',
                opacity=0.7,
                nbinsx=20
            ))
        
        if len(incorrect_probs) > 0:
            fig.add_trace(go.Histogram(
                x=incorrect_probs,
                name='Incorrect Predictions',
                marker_color='#DC3545',
                opacity=0.7,
                nbinsx=20
            ))
        
        fig.update_layout(
            barmode='overlay',
            title='Prediction Confidence Distribution',
            xaxis_title='Confidence Score',
            yaxis_title='Count',
            height=400
        )
        
        return fig
    
    def predict_single(self, model: AudioClassifierLightning,
                      spectrogram: torch.Tensor) -> Tuple[int, np.ndarray, str]:
        model.eval()
        device = next(model.parameters()).device
        
        if spectrogram.dim() == 3:
            spectrogram = spectrogram.unsqueeze(0)
        
        spectrogram = spectrogram.to(device)
        
        with torch.no_grad():
            logits = model(spectrogram)
            probs = torch.softmax(logits, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()
        
        probs_np = probs.cpu().numpy()[0]
        
        class_names = list(self.state.class_labels.keys())
        label_to_name = {v: k for k, v in self.state.class_labels.items()}
        class_name = label_to_name.get(pred_class, f"Unknown ({pred_class})")
        
        return pred_class, probs_np, class_name
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        if self.predictions is None or self.true_labels is None:
            return {}
        
        metrics = self._compute_metrics()
        
        return {
            **metrics,
            'num_samples': len(self.predictions),
            'num_correct': int(np.sum(self.predictions == self.true_labels)),
            'num_classes': self.state.ml_model_config.num_classes,
            'class_distribution': {
                name: int(np.sum(self.true_labels == idx))
                for name, idx in self.state.class_labels.items()
            }
        }
