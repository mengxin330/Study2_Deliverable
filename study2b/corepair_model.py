"""Study 2B model A: the delay of a connection comes from its core pair.

Same layer stack as ``SNN_synaptic_recurrent_delays`` (the Study 1 model), with one
substitution: the recurrent delay site is :class:`CorePairRecdel`, so
``recurrent_delays`` is derived from a 64x64 core-pair table instead of being a
256x256 per-synapse parameter.
"""
import torch
from spikingjelly.activation_based import layer

from delrec.networks_shd import (SNN, SNN_synaptic_recurrent_delays,
                                 modified_batchnorm, spike_registrator)

from .corepair_layer import CorePairRecdel

def make_model_class(assign, n_cores=64):
    """Build an SNN class bound to one fixed placement.

    A closure rather than a global because the trainer instantiates the class from
    a name lookup and would otherwise need the placement passed through the config.
    """
    assign = torch.as_tensor(assign, dtype=torch.long)

    class SNN_corepair(SNN_synaptic_recurrent_delays):
        def __init__(self, config):
            SNN.__init__(self, config)
            self.config = config
            self.register_buffer("corepair_assign", assign.clone())
            layers = []
            dim_buffer = config.input_size
            for idx, layer_dim in enumerate(config.hidden_layers):
                layers.append(torch.nn.Linear(dim_buffer, layer_dim, bias=config.bias))
                dim_buffer = layer_dim
                if config.use_batch_norm:
                    layers.append(modified_batchnorm(layer_dim, step_mode='m'))
                if config.no_delay_in_first_layer and idx == 0:
                    layers.append(config.neuron_module(
                        tau=config.tau, decay_input=config.decay_input,
                        v_reset=config.v_reset, v_threshold=config.v_threshold,
                        surrogate_function=config.surrogate_function,
                        detach_reset=config.detach_reset, step_mode=config.step_mode,
                        backend=config.backend, store_v_seq=config.store_v_seq,
                    ))
                else:
                    layers.append(CorePairRecdel(config, layer_dim,
                                                 config.neuron_module, assign=assign))
                layers.append(spike_registrator())
                layers.append(layer.Dropout(config.feedforward_dropout_rate, step_mode='m'))
            layers.append(torch.nn.Linear(dim_buffer, config.output_size, bias=config.bias))
            layers.append(config.neuron_module(
                tau=config.tau, decay_input=config.decay_input,
                v_reset=config.v_reset, v_threshold=1e8,
                surrogate_function=config.surrogate_function,
                detach_reset=config.detach_reset, step_mode=config.step_mode,
                backend=config.backend, store_v_seq=config.store_v_seq,
            ))
            self.layers = torch.nn.Sequential(*layers)
            self.init_weights()

        def clamp_delays(self):
            for m in self.layers:
                if isinstance(m, CorePairRecdel):
                    m.clamp_recurrent_delays()

        def round_pos(self):
            with torch.no_grad():
                for m in self.layers:
                    if isinstance(m, CorePairRecdel):
                        m.clamp_recurrent_delays()

    return SNN_corepair
