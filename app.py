import streamlit as st
import os
import numpy as np
import torch
import tempfile
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import librosa
import librosa.display
import matplotlib.pyplot as plt

from agents import (
    DataAgent, 
    ModelAgent, 
    TrainingAgent, 
    EvaluationAgent,
    PipelineState,
    AgentStatus
)

COLORS = {
    'primary': '#FF6B35',
    'secondary': '#4A90E2',
    'background': '#F8F9FA',
    'text': '#212529',
    'success': '#28A745',
    'grey': '#6C757D',
    'error': '#DC3545',
    'warning': '#FFC107'
}

st.set_page_config(
    page_title="Audio Classification Pipeline",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Fira+Code:wght@400;500&display=swap');
    
    .stApp {{
        background-color: {COLORS['background']};
    }}
    
    .main-header {{
        font-family: 'JetBrains Mono', monospace;
        color: {COLORS['text']};
        border-bottom: 3px solid {COLORS['primary']};
        padding-bottom: 10px;
        margin-bottom: 20px;
    }}
    
    .agent-card {{
        background: white;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border-left: 4px solid {COLORS['grey']};
    }}
    
    .agent-card.running {{
        border-left-color: {COLORS['secondary']};
        animation: pulse 2s infinite;
    }}
    
    .agent-card.completed {{
        border-left-color: {COLORS['success']};
    }}
    
    .agent-card.error {{
        border-left-color: {COLORS['error']};
    }}
    
    @keyframes pulse {{
        0% {{ opacity: 1; }}
        50% {{ opacity: 0.7; }}
        100% {{ opacity: 1; }}
    }}
    
    .metric-card {{
        background: white;
        border-radius: 8px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }}
    
    .metric-value {{
        font-family: 'Fira Code', monospace;
        font-size: 28px;
        font-weight: 600;
        color: {COLORS['primary']};
    }}
    
    .metric-label {{
        font-size: 14px;
        color: {COLORS['grey']};
        margin-top: 5px;
    }}
    
    .code-block {{
        font-family: 'Fira Code', monospace;
        background: #2D2D2D;
        color: #F8F8F2;
        padding: 15px;
        border-radius: 8px;
        overflow-x: auto;
    }}
    
    .status-badge {{
        display: inline-block;
        padding: 4px 12px;
        border-radius: 15px;
        font-size: 12px;
        font-weight: 500;
    }}
    
    .status-idle {{
        background: {COLORS['grey']};
        color: white;
    }}
    
    .status-running {{
        background: {COLORS['secondary']};
        color: white;
    }}
    
    .status-completed {{
        background: {COLORS['success']};
        color: white;
    }}
    
    .status-error {{
        background: {COLORS['error']};
        color: white;
    }}
    
    .section-header {{
        font-family: 'JetBrains Mono', monospace;
        color: {COLORS['text']};
        font-size: 18px;
        font-weight: 600;
        margin: 20px 0 10px 0;
        padding-bottom: 8px;
        border-bottom: 2px solid {COLORS['secondary']};
    }}
    
    .stButton > button {{
        background-color: {COLORS['primary']};
        color: white;
        border: none;
        border-radius: 5px;
        padding: 10px 20px;
        font-family: 'JetBrains Mono', monospace;
    }}
    
    .stButton > button:hover {{
        background-color: {COLORS['secondary']};
    }}
</style>
""", unsafe_allow_html=True)


def init_session_state():
    if 'pipeline_state' not in st.session_state:
        st.session_state.pipeline_state = PipelineState()
    
    if 'data_agent' not in st.session_state:
        st.session_state.data_agent = DataAgent(st.session_state.pipeline_state)
    
    if 'model_agent' not in st.session_state:
        st.session_state.model_agent = ModelAgent(st.session_state.pipeline_state)
    
    if 'training_agent' not in st.session_state:
        st.session_state.training_agent = TrainingAgent(st.session_state.pipeline_state)
    
    if 'evaluation_agent' not in st.session_state:
        st.session_state.evaluation_agent = EvaluationAgent(st.session_state.pipeline_state)
    
    if 'class_files' not in st.session_state:
        st.session_state.class_files = None
    
    if 'train_loader' not in st.session_state:
        st.session_state.train_loader = None
    
    if 'val_loader' not in st.session_state:
        st.session_state.val_loader = None
    
    if 'test_loader' not in st.session_state:
        st.session_state.test_loader = None


def render_agent_status(agent_name: str, agent_state):
    status = agent_state.status
    status_colors = {
        AgentStatus.IDLE: COLORS['grey'],
        AgentStatus.RUNNING: COLORS['secondary'],
        AgentStatus.COMPLETED: COLORS['success'],
        AgentStatus.ERROR: COLORS['error']
    }
    
    status_class = status.value
    color = status_colors.get(status, COLORS['grey'])
    
    st.markdown(f"""
    <div class="agent-card {status_class}">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <span style="font-weight: 600; font-family: 'JetBrains Mono', monospace;">{agent_name}</span>
            <span class="status-badge status-{status_class}">{status.value.upper()}</span>
        </div>
        <div style="margin-top: 10px; font-size: 13px; color: {COLORS['grey']};">
            {agent_state.message or 'Waiting...'}
        </div>
        {'<div style="margin-top: 8px;"><div style="background: #E0E0E0; border-radius: 4px; height: 6px;"><div style="background: ' + color + '; height: 6px; border-radius: 4px; width: ' + str(int(agent_state.progress * 100)) + '%;"></div></div></div>' if agent_state.progress > 0 else ''}
    </div>
    """, unsafe_allow_html=True)


def render_sidebar():
    with st.sidebar:
        st.markdown(f"""
        <div style="text-align: center; padding: 20px 0;">
            <h2 style="font-family: 'JetBrains Mono', monospace; color: {COLORS['primary']};">
                PyTorch Lightning
            </h2>
            <p style="color: {COLORS['grey']}; font-size: 12px;">Audio Classification Pipeline</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        st.markdown(f'<div class="section-header">Agent Status</div>', unsafe_allow_html=True)
        
        state = st.session_state.pipeline_state
        
        render_agent_status("Data Agent", state.data_agent)
        render_agent_status("Model Agent", state.model_agent)
        render_agent_status("Training Agent", state.training_agent)
        render_agent_status("Evaluation Agent", state.evaluation_agent)
        
        st.markdown("---")
        
        if st.button("Reset Pipeline", use_container_width=True):
            st.session_state.pipeline_state = PipelineState()
            st.session_state.data_agent = DataAgent(st.session_state.pipeline_state)
            st.session_state.model_agent = ModelAgent(st.session_state.pipeline_state)
            st.session_state.training_agent = TrainingAgent(st.session_state.pipeline_state)
            st.session_state.evaluation_agent = EvaluationAgent(st.session_state.pipeline_state)
            st.session_state.class_files = None
            st.session_state.train_loader = None
            st.session_state.val_loader = None
            st.session_state.test_loader = None
            st.rerun()


def render_data_section():
    st.markdown(f'<div class="section-header">Data Pipeline</div>', unsafe_allow_html=True)
    
    state = st.session_state.pipeline_state
    data_agent = st.session_state.data_agent
    
    tab1, tab2, tab3 = st.tabs(["Generate Data", "Upload Data", "Configuration"])
    
    with tab1:
        st.markdown("Generate synthetic audio data for testing the pipeline.")
        
        col1, col2 = st.columns(2)
        with col1:
            num_classes = st.slider("Number of Classes", 2, 10, 5)
        with col2:
            samples_per_class = st.slider("Samples per Class", 10, 100, 20)
        
        if st.button("Generate Synthetic Data", type="primary"):
            with st.spinner("Generating synthetic audio data..."):
                class_files = data_agent.generate_synthetic_data(
                    num_classes=num_classes,
                    samples_per_class=samples_per_class
                )
                st.session_state.class_files = class_files
                st.success(f"Generated {num_classes * samples_per_class} audio samples!")
    
    with tab2:
        st.markdown("Upload audio files organized by class folders.")
        
        uploaded_files = st.file_uploader(
            "Upload Audio Files",
            type=['wav', 'mp3', 'flac', 'ogg'],
            accept_multiple_files=True
        )
        
        if uploaded_files:
            st.info(f"Uploaded {len(uploaded_files)} files")
            
            class_name = st.text_input("Class Label for Uploaded Files", "unknown")
            
            if st.button("Process Uploaded Files"):
                os.makedirs(f"sample_audio/{class_name}", exist_ok=True)
                for file in uploaded_files:
                    file_path = f"sample_audio/{class_name}/{file.name}"
                    with open(file_path, 'wb') as f:
                        f.write(file.read())
                
                class_files = data_agent.scan_audio_files("sample_audio")
                st.session_state.class_files = class_files
                st.success("Files processed!")
    
    with tab3:
        st.markdown("Configure audio preprocessing parameters.")
        
        config = state.data_config
        
        col1, col2 = st.columns(2)
        
        with col1:
            config.sample_rate = st.number_input("Sample Rate (Hz)", 8000, 48000, config.sample_rate)
            config.n_mels = st.number_input("Mel Bands", 32, 256, config.n_mels)
            config.n_fft = st.number_input("FFT Size", 256, 4096, config.n_fft)
            config.hop_length = st.number_input("Hop Length", 128, 1024, config.hop_length)
        
        with col2:
            config.max_duration = st.number_input("Max Duration (sec)", 1.0, 30.0, config.max_duration)
            config.train_split = st.slider("Train Split", 0.5, 0.9, config.train_split)
            config.val_split = st.slider("Validation Split", 0.05, 0.3, config.val_split)
            config.augmentation_enabled = st.checkbox("Enable Augmentation", config.augmentation_enabled)
    
    if st.session_state.class_files:
        st.markdown("---")
        st.markdown("**Dataset Summary**")
        
        cols = st.columns(len(st.session_state.class_files))
        for i, (class_name, files) in enumerate(st.session_state.class_files.items()):
            with cols[i % len(cols)]:
                st.metric(class_name, len(files))
        
        if st.button("Prepare Data Loaders", type="primary"):
            with st.spinner("Preparing datasets..."):
                train_loader, val_loader, test_loader = data_agent.prepare_datasets(
                    class_files=st.session_state.class_files
                )
                st.session_state.train_loader = train_loader
                st.session_state.val_loader = val_loader
                st.session_state.test_loader = test_loader
                st.success("Data loaders ready!")


def render_model_section():
    st.markdown(f'<div class="section-header">Model Architecture</div>', unsafe_allow_html=True)
    
    state = st.session_state.pipeline_state
    model_agent = st.session_state.model_agent
    
    tab1, tab2, tab3 = st.tabs(["Configure", "Build Model", "Checkpoints"])
    
    with tab1:
        config = state.ml_model_config
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Network Architecture**")
            
            hidden_str = st.text_input(
                "Hidden Channels (comma-separated)", 
                ",".join(map(str, config.hidden_channels))
            )
            config.hidden_channels = [int(x.strip()) for x in hidden_str.split(",") if x.strip()]
            
            config.dropout_rate = st.slider("Dropout Rate", 0.0, 0.5, config.dropout_rate)
        
        with col2:
            st.markdown("**Training Parameters**")
            
            config.learning_rate = st.number_input(
                "Learning Rate", 
                min_value=1e-6, 
                max_value=1e-1, 
                value=config.learning_rate,
                format="%.6f"
            )
            config.weight_decay = st.number_input(
                "Weight Decay",
                min_value=0.0,
                max_value=1e-2,
                value=config.weight_decay,
                format="%.6f"
            )
    
    with tab2:
        st.markdown("Build the CNN model for audio classification.")
        
        if st.button("Build Model", type="primary"):
            with st.spinner("Building model architecture..."):
                model = model_agent.build_model()
                st.success("Model built successfully!")
        
        if model_agent.model is not None:
            summary = model_agent.get_model_summary()
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{summary.get('trainable_parameters', 0):,}</div>
                    <div class="metric-label">Parameters</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{summary.get('num_classes', 0)}</div>
                    <div class="metric-label">Classes</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{len(summary.get('hidden_channels', []))}</div>
                    <div class="metric-label">Conv Blocks</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{summary.get('dropout_rate', 0):.0%}</div>
                    <div class="metric-label">Dropout</div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            st.markdown("**Model Architecture:**")
            st.code(str(model_agent.model.model), language="python")
    
    with tab3:
        st.markdown("Save and load model checkpoints.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("Save Checkpoint"):
                if model_agent.model is not None:
                    path = model_agent.save_checkpoint()
                    st.success(f"Saved: {path}")
                else:
                    st.warning("No model to save!")
        
        with col2:
            checkpoint_files = []
            if os.path.exists("checkpoints"):
                checkpoint_files = [f for f in os.listdir("checkpoints") if f.endswith('.ckpt') or f.endswith('.pt')]
            
            if checkpoint_files:
                selected_ckpt = st.selectbox("Select Checkpoint", checkpoint_files)
                if st.button("Load Checkpoint"):
                    path = os.path.join("checkpoints", selected_ckpt)
                    if model_agent.load_checkpoint(path):
                        st.success(f"Loaded: {path}")
            else:
                st.info("No checkpoints available")


def render_training_section():
    st.markdown(f'<div class="section-header">Training Pipeline</div>', unsafe_allow_html=True)
    
    state = st.session_state.pipeline_state
    training_agent = st.session_state.training_agent
    model_agent = st.session_state.model_agent
    
    tab1, tab2, tab3 = st.tabs(["Configuration", "Train", "Progress"])
    
    with tab1:
        config = state.training_config
        
        col1, col2 = st.columns(2)
        
        with col1:
            config.max_epochs = st.number_input("Max Epochs", 1, 500, config.max_epochs)
            config.batch_size = st.selectbox("Batch Size", [8, 16, 32, 64, 128], index=[8, 16, 32, 64, 128].index(config.batch_size))
            config.early_stopping_patience = st.number_input("Early Stopping Patience", 1, 20, config.early_stopping_patience)
        
        with col2:
            config.log_every_n_steps = st.number_input("Log Every N Steps", 1, 100, config.log_every_n_steps)
            config.accelerator = st.selectbox("Accelerator", ["auto", "cpu", "gpu"], index=["auto", "cpu", "gpu"].index(config.accelerator))
    
    with tab2:
        ready_to_train = (
            st.session_state.train_loader is not None and
            st.session_state.val_loader is not None and
            model_agent.model is not None
        )
        
        if not ready_to_train:
            st.warning("Please prepare data and build model first!")
            if st.session_state.train_loader is None:
                st.info("Data loaders not ready")
            if model_agent.model is None:
                st.info("Model not built")
        else:
            st.success("Ready to train!")
            
            if st.button("Start Training", type="primary", disabled=not ready_to_train):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                def update_progress(epoch, max_epochs, metrics):
                    progress = (epoch + 1) / max_epochs
                    progress_bar.progress(progress)
                    status_text.text(
                        f"Epoch {epoch + 1}/{max_epochs} | "
                        f"Loss: {metrics['train_loss']:.4f} | "
                        f"Val Acc: {metrics['val_acc']:.2%}"
                    )
                
                training_agent.set_progress_callback(update_progress)
                
                with st.spinner("Training in progress..."):
                    metrics = training_agent.train(
                        model_agent.model,
                        st.session_state.train_loader,
                        st.session_state.val_loader
                    )
                
                if 'error' not in metrics:
                    st.success(f"Training complete! Best accuracy: {metrics.get('best_val_acc', 0):.2%}")
                    st.balloons()
                else:
                    st.error(f"Training error: {metrics['error']}")
    
    with tab3:
        if state.metrics_history:
            eval_agent = st.session_state.evaluation_agent
            fig = eval_agent.plot_training_curves()
            if fig:
                st.plotly_chart(fig, use_container_width=True)
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Best Epoch", state.best_epoch + 1)
            with col2:
                st.metric("Best Val Accuracy", f"{state.best_val_accuracy:.2%}")
            with col3:
                if state.metrics_history:
                    st.metric("Final Train Loss", f"{state.metrics_history[-1].train_loss:.4f}")
            with col4:
                if state.metrics_history:
                    st.metric("Final Val Loss", f"{state.metrics_history[-1].val_loss:.4f}")
        else:
            st.info("No training history yet. Start training to see progress.")


def render_evaluation_section():
    st.markdown(f'<div class="section-header">Model Evaluation</div>', unsafe_allow_html=True)
    
    state = st.session_state.pipeline_state
    eval_agent = st.session_state.evaluation_agent
    model_agent = st.session_state.model_agent
    
    tab1, tab2, tab3, tab4 = st.tabs(["Evaluate", "Metrics", "Predictions", "Export"])
    
    with tab1:
        ready_to_eval = (
            st.session_state.test_loader is not None and
            model_agent.model is not None
        )
        
        if not ready_to_eval:
            st.warning("Please prepare data and train model first!")
        else:
            if st.button("Run Evaluation", type="primary"):
                with st.spinner("Evaluating model..."):
                    metrics = eval_agent.evaluate(
                        model_agent.model,
                        st.session_state.test_loader
                    )
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Accuracy", f"{metrics['accuracy']:.2%}")
                with col2:
                    st.metric("Precision", f"{metrics['precision']:.2%}")
                with col3:
                    st.metric("Recall", f"{metrics['recall']:.2%}")
                with col4:
                    st.metric("F1 Score", f"{metrics['f1_score']:.2%}")
    
    with tab2:
        if state.confusion_matrix is not None:
            col1, col2 = st.columns(2)
            
            with col1:
                fig = eval_agent.plot_confusion_matrix()
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = eval_agent.plot_class_performance()
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
            
            fig = eval_agent.plot_prediction_confidence()
            if fig:
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Run evaluation first to see metrics.")
    
    with tab3:
        st.markdown("Test the model with a single audio file.")
        
        uploaded_file = st.file_uploader("Upload Audio for Prediction", type=['wav', 'mp3', 'flac'])
        
        if uploaded_file is not None and model_agent.model is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name
            
            try:
                waveform, mel_spec = st.session_state.data_agent.get_sample_spectrogram(tmp_path)
                
                if waveform is not None:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("**Waveform**")
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            y=waveform,
                            mode='lines',
                            line=dict(color=COLORS['primary'], width=1)
                        ))
                        fig.update_layout(
                            height=200,
                            margin=dict(l=20, r=20, t=20, b=20),
                            xaxis_title="Samples",
                            yaxis_title="Amplitude"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        st.markdown("**Mel Spectrogram**")
                        fig = go.Figure()
                        fig.add_trace(go.Heatmap(
                            z=mel_spec,
                            colorscale='Viridis'
                        ))
                        fig.update_layout(
                            height=200,
                            margin=dict(l=20, r=20, t=20, b=20),
                            xaxis_title="Time",
                            yaxis_title="Mel Bands"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    
                    if st.button("Predict"):
                        mel_tensor = torch.tensor(mel_spec).unsqueeze(0).unsqueeze(0).float()
                        pred_class, probs, class_name = eval_agent.predict_single(
                            model_agent.model, mel_tensor
                        )
                        
                        st.success(f"**Predicted Class: {class_name}** (confidence: {probs[pred_class]:.2%})")
                        
                        fig = go.Figure()
                        class_names = list(state.class_labels.keys())
                        fig.add_trace(go.Bar(
                            x=class_names,
                            y=probs,
                            marker_color=[COLORS['primary'] if i == pred_class else COLORS['grey'] 
                                         for i in range(len(class_names))]
                        ))
                        fig.update_layout(
                            title="Prediction Probabilities",
                            xaxis_title="Class",
                            yaxis_title="Probability",
                            yaxis=dict(range=[0, 1]),
                            height=300
                        )
                        st.plotly_chart(fig, use_container_width=True)
            
            finally:
                os.unlink(tmp_path)
    
    with tab4:
        st.markdown("Export trained model for deployment.")
        
        if model_agent.model is None:
            st.warning("No model to export. Build and train a model first.")
        else:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**TorchScript Export**")
                st.markdown("Optimized for production inference with PyTorch.")
                
                if st.button("Export TorchScript"):
                    with st.spinner("Exporting..."):
                        path = model_agent.export_torchscript()
                        if path:
                            st.success(f"Exported to: {path}")
                            with open(path, 'rb') as f:
                                st.download_button(
                                    "Download TorchScript Model",
                                    f,
                                    file_name="model_scripted.pt",
                                    mime="application/octet-stream"
                                )
            
            with col2:
                st.markdown("**ONNX Export**")
                st.markdown("Cross-platform compatible model format.")
                
                if st.button("Export ONNX"):
                    with st.spinner("Exporting..."):
                        path = model_agent.export_onnx()
                        if path:
                            st.success(f"Exported to: {path}")
                            with open(path, 'rb') as f:
                                st.download_button(
                                    "Download ONNX Model",
                                    f,
                                    file_name="model.onnx",
                                    mime="application/octet-stream"
                                )


def main():
    init_session_state()
    
    render_sidebar()
    
    st.markdown(f"""
    <h1 class="main-header">
        Audio Classification Pipeline
    </h1>
    """, unsafe_allow_html=True)
    
    st.markdown(f"""
    <p style="color: {COLORS['grey']}; font-family: 'JetBrains Mono', monospace;">
        PyTorch Lightning-based training pipeline for audio classification with modular agent architecture.
    </p>
    """, unsafe_allow_html=True)
    
    main_tabs = st.tabs(["Data", "Model", "Training", "Evaluation"])
    
    with main_tabs[0]:
        render_data_section()
    
    with main_tabs[1]:
        render_model_section()
    
    with main_tabs[2]:
        render_training_section()
    
    with main_tabs[3]:
        render_evaluation_section()
    
    st.markdown("---")
    st.markdown(f"""
    <div style="text-align: center; padding: 20px; color: {COLORS['grey']}; font-size: 12px;">
        <p>PyTorch Lightning Audio Classification Pipeline</p>
        <p style="font-family: 'Fira Code', monospace;">
            Built with 
            <span style="color: {COLORS['primary']};">PyTorch Lightning</span> + 
            <span style="color: {COLORS['secondary']};">Streamlit</span>
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
