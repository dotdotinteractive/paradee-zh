"""Single-voice text-side student: width-scaled instances of Kokoro's own modules
(CustomAlbert, ProsodyPredictor, TextEncoder) with a learned constant style vector in place
of the voice input, plus a projection to the teacher's 512-channel asr space so the frozen
teacher decoder can consume its output."""
import torch, torch.nn as nn
from transformers import AlbertConfig
from kokoro.modules import CustomAlbert, ProsodyPredictor, TextEncoder

PRESETS = {  # name: (albert hidden, albert layers, albert heads, hidden_dim, style_dim, n_layer)
    # "<name>+mlp" variants use a 2-layer nonlinear asr projection (the teacher asr features are rank ~430 for 99% variance)
    "xs": (128, 4, 4, 128, 16, 2),
    "s":  (256, 6, 4, 192, 32, 3),
    "m":  (384, 6, 6, 256, 32, 3),
    "l":  (512, 8, 8, 384, 64, 3),
}

class TextStudent(nn.Module):
    def __init__(self, preset="s", n_token=178, teacher_dim=512, max_dur=50, n_voices=1):
        super().__init__()
        mlp = preset.endswith("+mlp"); preset = preset.replace("+mlp", "")
        ah, al, an, hd, sd, nl = PRESETS[preset]
        self.bert = CustomAlbert(AlbertConfig(vocab_size=n_token, hidden_size=ah, num_attention_heads=an,
                                              intermediate_size=ah * 3, num_hidden_layers=al,
                                              max_position_embeddings=512, embedding_size=min(128, ah), dropout=0.1))
        self.bert_encoder = nn.Linear(ah, hd)
        self.predictor = ProsodyPredictor(style_dim=sd, d_hid=hd, nlayers=nl, max_dur=max_dur, dropout=0.1)
        self.text_encoder = TextEncoder(channels=hd, kernel_size=5, depth=nl, n_symbols=n_token)
        self.asr_proj = (nn.Sequential(nn.Linear(hd, teacher_dim), nn.GELU(), nn.Linear(teacher_dim, teacher_dim)) if mlp
                         else nn.Linear(hd, teacher_dim))
        self.style = nn.Parameter(torch.randn(n_voices, sd) * 0.1)  # one learned vector per voice (row 0 = af_heart)

    def f0n_by_length(self, en, s, frame_lengths):
        """Run F0Ntrain without cross-row frame padding by grouping equal true frame lengths.
        en [B,C,Fmax] is teacher-forced frame features, frame_lengths [B] is each row's true F.
        This preserves gradients while making BiLSTM/InstanceNorm see the same sequence lengths as inference."""
        B, _, fm = en.shape
        fl = frame_lengths.detach().cpu().long()
        F0 = en.new_zeros(B, 2 * fm); N = en.new_zeros(B, 2 * fm)
        for f in torch.unique(fl).tolist():
            f = int(f); idx = (fl == f).nonzero(as_tuple=True)[0]
            f0, n = self.predictor.F0Ntrain(en[idx, :, :f], s[idx])
            F0[idx, :2 * f] = f0; N[idx, :2 * f] = n
        return F0, N

    def forward(self, ids, lengths, aln=None, voice=None, frame_lengths=None):
        """ids [B,T] long, lengths [B]. aln: optional teacher alignment [B,T,F] (teacher forcing). voice: [B] long (default voice 0).
        Returns dur [B,T] (pre-round sigmoid sums), F0 [B,2F], N [B,2F], asr_tok [B,512,T]."""
        B, T = ids.shape
        mask = torch.arange(T, device=ids.device)[None].expand(B, -1) >= lengths[:, None]
        s = self.style[voice] if voice is not None else self.style[:1].expand(B, -1)
        bert = self.bert(ids, attention_mask=(~mask).int())
        d_en = self.bert_encoder(bert).transpose(-1, -2)
        d = self.predictor.text_encoder(d_en, s, lengths, mask)
        len_cpu = lengths if lengths.device.type == "cpu" else lengths.to("cpu")
        packed = nn.utils.rnn.pack_padded_sequence(d, len_cpu, batch_first=True, enforce_sorted=False)
        self.predictor.lstm.flatten_parameters()
        x, _ = self.predictor.lstm(packed)
        x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True, total_length=T)
        dur = torch.sigmoid(self.predictor.duration_proj(x)).sum(-1)
        t_en = self.text_encoder(ids, lengths, mask)
        asr_tok = self.asr_proj(t_en.transpose(-1, -2)).transpose(-1, -2)
        if aln is None:
            return dur, None, None, asr_tok
        en = d.transpose(-1, -2) @ aln
        if frame_lengths is not None:
            F0, N = self.f0n_by_length(en, s, frame_lengths)
        else:
            F0, N = self.predictor.F0Ntrain(en, s)
        return dur, F0, N, asr_tok

def load_voices(model, state):
    """Load a checkpoint into a model whose style table may have more rows: extra voices start from voice 0's vector."""
    st = dict(state); w = st["style"]
    if w.shape[0] < model.style.shape[0]: st["style"] = torch.cat([w, w[:1].repeat(model.style.shape[0] - w.shape[0], 1)])
    return model.load_state_dict(st)

def alignment(pred_dur, F=None):
    """pred_dur [T] long -> [T, F] one-hot expansion matrix."""
    idx = torch.repeat_interleave(torch.arange(len(pred_dur), device=pred_dur.device), pred_dur)
    F = F or len(idx)
    a = torch.zeros(len(pred_dur), F, device=pred_dur.device); a[idx[:F], torch.arange(min(F, len(idx)), device=pred_dur.device)] = 1
    return a

if __name__ == "__main__":
    for p in list(PRESETS) + ["s+mlp"]:
        m = TextStudent(p); n = sum(x.numel() for x in m.parameters())
        parts = {k: sum(x.numel() for x in getattr(m, k).parameters()) for k in ["bert", "predictor", "text_encoder", "asr_proj"]}
        print(f"{p}: {n/1e6:.2f}M  " + "  ".join(f"{k} {v/1e6:.2f}M" for k, v in parts.items()))
