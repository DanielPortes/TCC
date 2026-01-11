import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from typing import Optional, Tuple
from .base import BaseLightningModule
from src.training.callbacks import TeacherForcingScheduler

class Attention(nn.Module):
    def __init__(self, hidden_dim_encoder: int, hidden_dim_decoder: int):
        super().__init__()
        self.attn_W_h = nn.Linear(hidden_dim_decoder, hidden_dim_decoder, bias=False)
        self.attn_W_s = nn.Linear(hidden_dim_encoder, hidden_dim_decoder, bias=False)
        self.attn_v = nn.Linear(hidden_dim_decoder, 1, bias=False)

    def forward(self, decoder_hidden_state_t: torch.Tensor, encoder_outputs: torch.Tensor) -> torch.Tensor:
        # Score = v * tanh(W_h * h_decoder + W_s * h_encoder)
        query_proj = self.attn_W_h(decoder_hidden_state_t).unsqueeze(1)
        key_proj = self.attn_W_s(encoder_outputs)
        energy = torch.tanh(query_proj + key_proj)
        attention_scores = self.attn_v(energy).squeeze(2)
        return F.softmax(attention_scores, dim=1)

class EncoderWithAttention(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float, bidirectional: bool):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        self.layernorm = nn.LayerNorm(input_dim)
        self.bidirectional = bidirectional
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.dtype == torch.float64:
            x = x.float()
        x_norm = self.layernorm(x)
        encoder_outputs, (hidden, cell) = self.lstm(x_norm)
        return encoder_outputs, hidden, cell

class DecoderWithAttention(nn.Module):
    def __init__(self, input_dim_decoder_step: int, hidden_dim_decoder: int, hidden_dim_encoder: int, num_layers: int,
                 dropout: float, bidirectional_encoder: bool):
        super().__init__()
        encoder_output_dim = hidden_dim_encoder * 2 if bidirectional_encoder else hidden_dim_encoder
        self.attention = Attention(encoder_output_dim, hidden_dim_decoder)
        
        # O input do decoder será: [target_anterior, exogenas] + context_vector
        lstm_input_dim = input_dim_decoder_step + encoder_output_dim
        
        self.lstm = nn.LSTM(
            lstm_input_dim, hidden_dim_decoder, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Saída projeta apenas o "delta" ou "resíduo"
        self.fc_out = nn.Linear(hidden_dim_decoder + encoder_output_dim, 2) 
        self.layernorm_input = nn.LayerNorm(lstm_input_dim)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x_step_full: torch.Tensor, prev_decoder_hidden: torch.Tensor,
                prev_decoder_cell: torch.Tensor, encoder_outputs: torch.Tensor) -> Tuple:
        
        # 1. Calcular Atenção
        query_hidden = prev_decoder_hidden[-1] # Pega a última camada
        attention_weights = self.attention(query_hidden, encoder_outputs)
        context_vector = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs)

        if x_step_full.dtype == torch.float64:
            x_step_full = x_step_full.float()

        # 2. Concatenar input + contexto
        lstm_input = torch.cat((x_step_full, context_vector), dim=2)
        lstm_input_norm = self.layernorm_input(lstm_input)

        # 3. Passo LSTM
        decoder_output, (hidden, cell) = self.lstm(lstm_input_norm, (prev_decoder_hidden, prev_decoder_cell))

        # 4. Predição (Delta)
        output_fc_input = torch.cat((decoder_output.squeeze(1), context_vector.squeeze(1)), dim=1)
        output_fc_input_dropout = self.dropout_layer(output_fc_input)
        prediction_params = self.fc_out(output_fc_input_dropout)
        
        delta_mean, logvar = prediction_params[:, 0], prediction_params[:, 1]
        
        return delta_mean, logvar, hidden, cell, attention_weights

class Seq2SeqAttention(nn.Module):
    def __init__(self, encoder: EncoderWithAttention, decoder: DecoderWithAttention,
                 fc_transform_hidden: Optional[nn.Linear], fc_transform_cell: Optional[nn.Linear],
                 out_seq_len: int, decoder_input_dim_target_only: int, 
                 residual_learning: bool = True): # Default True agora!
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.fc_transform_hidden = fc_transform_hidden
        self.fc_transform_cell = fc_transform_cell
        self.out_seq_len = out_seq_len
        self.decoder_input_dim_target_only = decoder_input_dim_target_only
        self.residual_learning = residual_learning

    def forward(
        self,
        encoder_input: torch.Tensor,
        decoder_input: torch.Tensor,
        target_normalized: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        
        batch_size = encoder_input.size(0)
        device = encoder_input.device
        
        # 1. Encode
        encoder_outputs, hidden, cell = self.encoder(encoder_input)

        # Adaptar hidden state se bidirecional -> unidirecional (decoder)
        if self.fc_transform_hidden is not None and self.fc_transform_cell is not None:
            if self.encoder.bidirectional:
                hidden = hidden.view(self.encoder.num_layers, 2, batch_size, self.encoder.hidden_dim)
                # Concatena direções: (layers, batch, hidden*2)
                hidden = torch.cat((hidden[:, 0, :, :], hidden[:, 1, :, :]), dim=2)
                
                cell = cell.view(self.encoder.num_layers, 2, batch_size, self.encoder.hidden_dim)
                cell = torch.cat((cell[:, 0, :, :], cell[:, 1, :, :]), dim=2)
            
            hidden = self.fc_transform_hidden(hidden)
            cell = self.fc_transform_cell(cell)

        # Preparar tensores de saída
        means = torch.empty(batch_size, self.out_seq_len, device=device)
        logvars = torch.empty(batch_size, self.out_seq_len, device=device)
        attn_weights_all = torch.empty(batch_size, self.out_seq_len, encoder_outputs.size(1), device=device)

        # 2. Inicialização do Decoder
        # O primeiro input do decoder é o ÚLTIMO valor do Target conhecido (no encoder input)
        # Assumindo que a última coluna do encoder_input é algo que correlaciona ou o próprio target é feature
        # Mas o jeito seguro é pegar do decoder_input[:, 0, :] que preparamos no Dataset
        
        current_step_input = decoder_input[:, 0, :].unsqueeze(1)
        
        # Valor base para residual: O último valor real conhecido
        # No dataset, decoder_input[:, 0, 0] contém o valor de t-1 (shiftado)
        last_prediction = current_step_input[:, 0, 0] 

        use_tf_votes = torch.rand((batch_size, self.out_seq_len), device=device) < teacher_forcing_ratio

        for t in range(self.out_seq_len):
            # O decoder prevê o DELTA ou o valor absoluto?
            # Se residual_learning=True, o decoder prevê o DELTA.
            
            delta_mean, logvar_t, hidden, cell, attn_weights = self.decoder(
                current_step_input, hidden, cell, encoder_outputs
            )
            
            if self.residual_learning:
                # Previsão final = Base anterior + Delta predito
                step_prediction = last_prediction + delta_mean
            else:
                step_prediction = delta_mean

            means[:, t] = step_prediction
            logvars[:, t] = logvar_t
            attn_weights_all[:, t] = attn_weights

            # Preparar input para o próximo passo (t+1)
            if t < self.out_seq_len - 1:
                # Decide se usa Teacher Forcing
                # Vectorized decision to avoid killing TF for batch > 1
                next_val = step_prediction.detach()
                
                if target_normalized is not None:
                    use_teacher_force = use_tf_votes[:, t]
                    target_t = target_normalized[:, t]
                    next_val = torch.where(use_teacher_force, target_t, next_val)
                
                # Atualiza a base para o próximo residual (sempre usa o valor efetivamente inputado)
                last_prediction = next_val

                # Pega as features exógenas futuras (tempo, clima previsto, etc)
                next_exog = decoder_input[:, t + 1, self.decoder_input_dim_target_only:]
                
                # Monta o vetor de entrada: [valor_anterior, exogenas]
                current_step_input = torch.cat((next_val.unsqueeze(1), next_exog), dim=1).unsqueeze(1)

        stds = torch.sqrt(torch.exp(logvars))
        return means, stds, attn_weights_all

class Seq2SeqAttnScheduledLightningModule(BaseLightningModule):
    def __init__(self, encoder_input_dim, decoder_input_dim_target_only, decoder_exog_dim,
                 hidden_dim_encoder, hidden_dim_decoder, num_layers, dropout, lr, out_seq_len,
                 scheduled_sampling_params, bidirectional_encoder=False,
                 residual_learning: bool = True, # Default para True!
                 compile_model: bool = False, compile_mode: str = "reduce-overhead",
                 log_attention: bool = True, log_attention_every_n_epochs: int = 5, **kwargs):
        super().__init__()
        self.save_hyperparameters()
        
        encoder = EncoderWithAttention(
            encoder_input_dim, hidden_dim_encoder, num_layers, dropout,
            bidirectional=self.hparams.bidirectional_encoder
        )
        
        input_dim_decoder_step = decoder_input_dim_target_only + decoder_exog_dim
        
        decoder = DecoderWithAttention(
            input_dim_decoder_step, hidden_dim_decoder, hidden_dim_encoder, num_layers, dropout,
            bidirectional_encoder=self.hparams.bidirectional_encoder
        )
        
        fc_transform_hidden = None
        fc_transform_cell = None
        encoder_hidden_dim_for_transform = hidden_dim_encoder * 2 if self.hparams.bidirectional_encoder else hidden_dim_encoder
        
        if encoder_hidden_dim_for_transform != hidden_dim_decoder:
            fc_transform_hidden = nn.Linear(encoder_hidden_dim_for_transform, hidden_dim_decoder)
            fc_transform_cell = nn.Linear(encoder_hidden_dim_for_transform, hidden_dim_decoder)
            
        self.model = Seq2SeqAttention(
            encoder, decoder, fc_transform_hidden, fc_transform_cell, out_seq_len,
            decoder_input_dim_target_only, residual_learning=residual_learning
        )
        
        if compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model, mode=compile_mode)
            
        self.use_scheduled_sampling = scheduled_sampling_params.get('enabled', False)
        if self.use_scheduled_sampling:
            self.teacher_forcing_scheduler = TeacherForcingScheduler(**scheduled_sampling_params)
            
        self.val_attention_weights_last_batch = None
        self.test_attention_weights = []

    def forward(self, batch):
        self.eval()
        encoder_input = batch["encoder_input"]
        decoder_input = batch["decoder_input"]
        with torch.no_grad():
            means_norm, _, _ = self.model(encoder_input, decoder_input, teacher_forcing_ratio=0.0)
        return means_norm

    def predict_step(self, batch):
        encoder_input = batch["encoder_input"]
        decoder_input = batch["decoder_input"]
        
        teacher_forcing_ratio = 0.0
        target_normalized = None
        
        if self.training:
            target_normalized = batch["target_normalized"]
            if self.use_scheduled_sampling:
                teacher_forcing_ratio = self.teacher_forcing_scheduler.get_ratio(self.current_epoch)
            else:
                teacher_forcing_ratio = 1.0 # Full teacher forcing se não tiver schedule
        
        means_norm, stds_norm, attention_weights = self.model(
            encoder_input,
            decoder_input,
            target_normalized,
            teacher_forcing_ratio
        )
        
        # Lógica de logging de atenção (mantida igual)
        try:
            if self.trainer:
                if self.trainer.validating:
                    log_attention = self.hparams.get("log_attention", True)
                    log_every = int(self.hparams.get("log_attention_every_n_epochs", 5))
                    if log_attention and log_every > 0 and self.current_epoch % log_every == 0:
                        self.val_attention_weights_last_batch = attention_weights.detach().cpu()
        except RuntimeError:
            pass
            
        return means_norm, stds_norm

    # Hooks de ciclo de vida (mantidos iguais)
    def on_test_start(self):
        super().on_test_start()
        self.test_attention_weights = []

    def on_validation_epoch_start(self):
        self.val_attention_weights_last_batch = None

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        log_attention = self.hparams.get("log_attention", True)
        log_every = int(self.hparams.get("log_attention_every_n_epochs", 5))
        
        if log_attention and log_every > 0 and self.current_epoch % log_every == 0 and self.val_attention_weights_last_batch is not None and self.logger and self.trainer:
            try:
                attention_sample = self.val_attention_weights_last_batch[0].numpy()
                fig, ax = plt.subplots(figsize=(8, 5))
                cax = ax.matshow(attention_sample, cmap='viridis', aspect='auto')
                fig.colorbar(cax)
                ax.set_xlabel("Encoder Timesteps (Input)")
                ax.set_ylabel("Decoder Timesteps (Output)")
                ax.set_title(f"Attention Weights - Ep {self.current_epoch}")
                
                run_id = self.logger.run_id
                artifact_filename = f"plots/val_attn_ep_{self.current_epoch:03d}.png"
                
                if hasattr(self.logger.experiment, "log_figure"):
                    self.logger.experiment.log_figure(run_id, fig, artifact_filename)
                plt.close(fig)
            except Exception as e:
                print(f"Aviso: Não foi possível plotar atenção: {e}")
