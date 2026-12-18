"""Delay realised from the placement: one delay per (source core, target core) pair.

Study 2B model A (no residual).  Instead of the per-synapse ``(N, N)`` delay
parameter of ``synaptic_recdel``, this layer holds a ``(n_cores, n_cores)``
parameter and the delay of connection (i, j) is

    d_ij = D[core(i), core(j)]

where ``core`` is the fixed placement of the 256 hidden neurons on the 8x8 mesh.

Nothing in DelRec is modified.  The parameter keeps the name ``recurrent_delays``
so that DelRec's optimiser builder (``delrec.training.shd.init_optim_sche``) and
its log/checkpoint code pick it up unchanged; only the forward scan is overridden
to expand the 64x64 table through the placement before calling the same mask
construction.
"""
import torch

from delrec.delay_layers import synaptic_recdel


class CorePairRecdel(synaptic_recdel):
    """synaptic_recdel whose delay depends only on the core pair."""

    def __init__(self, config, neurons, neuron_module=None, assign=None):
        if assign is None:
            assign = getattr(config, "corepair_assign", None)
        if assign is None:
            raise ValueError("CorePairRecdel needs a placement: pass assign= or "
                             "config.corepair_assign")
        super().__init__(config, neurons, neuron_module)
        # the fused triton/eventdriven kernels assume an (N,N) delay matrix; the
        # pure-torch v2 path is the one that reads our expanded table
        self.forward_version = "v2"

        # replace the (N,N) per-synapse parameter with the (n_cores,n_cores) table
        self._assign_cp = torch.as_tensor(assign, dtype=torch.long)
        n_cores = int(getattr(config, "n_cores", 0)) or 64
        # NB: keep the attribute name: shd.init_optim_sche collects
        #     m.recurrent_delays into the delay param group
        self.recurrent_delays = torch.nn.Parameter(torch.zeros(n_cores, n_cores),
                                                   requires_grad=True)
        self.init_corepair_delays()

    def init_corepair_delays(self):
        if getattr(self.config, "init_rec_delay", "uniform") == "half_normal":
            half_normal = torch.abs(torch.randn_like(self.recurrent_delays)
                                    * self.config.delay_std_init)
            self.recurrent_delays.data.copy_(half_normal)
            self.recurrent_delays.data.clamp_(min=0.0)
        else:
            torch.nn.init.uniform_(self.recurrent_delays,
                                   a=self.config.init_recdel_offset,
                                   b=self.config.max_rec_delay)
            self.recurrent_delays.data.clamp_(min=0.0)

    def effective_delays(self):
        a = self._assign_cp.to(self.recurrent_delays.device)
        return self.recurrent_delays[a[:, None], a[None, :]]

    # ---- pure-torch scan (same as SynapticTorchScans.multi_step_forward_v2),
    #      with d coming from the expanded core-pair table -------------------
    def multi_step_forward_v2(self, x_seq: torch.Tensor):
        device = x_seq.device
        dtype = x_seq.dtype
        T, B, N = x_seq.shape
        y_seq = []

        W = self.recurrent_weights.to(device=device, dtype=dtype)
        d = self.effective_delays().to(device=device, dtype=dtype)
        if self.round_delays:
            d = d + (d.round() - d).detach()

        mask, L = self._build_mask(d, device, dtype)

        if L >= 2:
            Wm = W.unsqueeze(-1) * mask
            Wm_flip = Wm[..., 1:L].flip(-1).reshape(N, N * (L - 1))
            y_window = torch.zeros(B, N, L - 1, device=device, dtype=dtype)
        else:
            Wm_flip = None
            y_window = None

        rec_now_seq = []
        if self.store_v_seq:
            v_seq = []

        for t in range(T):
            if L >= 2:
                rec_now = y_window.reshape(B, N * (L - 1)) @ Wm_flip.t()
            else:
                rec_now = torch.zeros(B, N, device=device, dtype=dtype)

            if self.use_rec_bias:
                rec_now = rec_now + self.recurrent_bias

            rec_now_seq.append(rec_now)
            y = self.neuron_module.single_step_forward(
                x_seq[t] + self.dropout(rec_now))

            if L >= 2:
                y_window = torch.cat([y_window[..., 1:], y.unsqueeze(-1)], dim=-1)

            y_seq.append(y)
            if self.store_v_seq:
                v_seq.append(self.neuron_module.v)

        self.x_seq = x_seq
        self.rec_now_seq = torch.stack(rec_now_seq)
        if self.store_v_seq:
            self.v_seq = torch.stack(v_seq)
        return torch.stack(y_seq)
