"""IQ + VC + iSLIP 版本的片上网模型（对齐 BookSim 2 的微架构）。

与 ``net/``（output-queued）的区别只在一处：模拟器。

    net/      output-queued，每 (node, port) 一条 FIFO，无 VC，满了丢包
    net_iq/   input-queued，每 (node, in_port, vc) 一条 FIFO，
              16 VC x 8 flits，iSLIP 两级仲裁，credit 反压不丢包

**拓扑、路由、多播构造、placement 原样复用 ``net/`` 的实现**，不复制一份。
这样两套模型喂进去的消息流逐条相同，flit_hops 的差异只可能来自微架构，
不会混入拓扑或放置的版本分叉。

BookSim 2 的参考对应关系：
    router cfg        iq
    num_vcs           16
    vc_buf_size       8
    vc_allocator      islip
    sw_allocator      islip
    routing_delay     1
    vc_alloc_delay    1
    sw_alloc_delay    1
    st_prepare_delay  0
    st_final_delay    1
"""

import sys
from pathlib import Path

# 复用 net/ 里与微架构无关的部分
_VERIFY = Path(__file__).resolve().parent.parent
if str(_VERIFY) not in sys.path:
    sys.path.insert(0, str(_VERIFY))

from net.topology import Mesh                                   # noqa: E402
from net.placement import (Placement, LayerSpec, layers_for,    # noqa: E402
                           fanout_targets, spikes_to_messages)
from net.multicast import (build_messages, build_unicast,       # noqa: E402
                           build_dual_path)

from .iq_sim import simulate_network_iq, msg_len_flits          # noqa: E402

__all__ = [
    "Mesh",
    "simulate_network_iq",
    "msg_len_flits",
    "build_messages",
    "build_unicast",
    "build_dual_path",
    "Placement",
    "LayerSpec",
    "layers_for",
    "fanout_targets",
    "spikes_to_messages",
]
